//go:build darwin || linux

package main

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"syscall"
	"time"
)

const (
	// Allow for both of Codex exec's 45-second shutdown waits.
	codexShutdownGrace = 95 * time.Second
	codexRescanDelay   = time.Second
	codexKillGrace     = time.Second
	codexExitPoll      = 50 * time.Millisecond

	// Status 3 means the interrupted run published validated auth after
	// every matched Codex exited without escalation, or never started.
	codexInterruptedStatus = 3
	// Status 4 means the credential is unknown, even if publication succeeded.
	// A Codex process was killed or its clean shutdown could not be verified.
	codexUnknownStatus = 4
)

type codexInterruption struct {
	signal  os.Signal
	unknown bool
	err     error
}

func (interrupted *codexInterruption) Error() string {
	message := fmt.Sprintf("trusted generation interrupted by %s", interrupted.signal)
	if interrupted.unknown {
		message += "; Codex auth state is unknown"
	}
	if interrupted.err != nil {
		message += ": " + interrupted.err.Error()
	}
	return message
}

func supervisorExitStatus(err error) int {
	if err == nil {
		return 0
	}
	var interrupted *codexInterruption
	if errors.As(err, &interrupted) {
		if interrupted.unknown {
			return codexUnknownStatus
		}
		return codexInterruptedStatus
	}
	return 2
}

func runCodexGeneration(command *exec.Cmd, codexPath string, signals <-chan os.Signal, grace time.Duration) error {
	select {
	case sig := <-signals:
		return &codexInterruption{signal: sig}
	default:
	}
	// A signal sent to the supervisor's group must reach Codex through the
	// shutdown sequence, including when the incoming signal is itself SIGINT.
	command.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := command.Start(); err != nil {
		return fmt.Errorf("could not start trusted generation: %w", err)
	}
	done := make(chan error, 1)
	go func() { done <- command.Wait() }()
	select {
	case err := <-done:
		if err != nil {
			return fmt.Errorf("trusted generation failed: %w", err)
		}
		return nil
	case sig := <-signals:
		killed, err := stopCodexGeneration(command.Process, codexPath, grace)
		<-done
		return &codexInterruption{signal: sig, unknown: killed || err != nil, err: err}
	}
}

type processInfo struct {
	pid       int
	parentPID int
	startTime uint64
	exited    bool
}

type processIdentity struct {
	pid       int
	startTime uint64
}

func (identity processIdentity) running() (bool, error) {
	current, err := readProcess(identity.pid)
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	return err == nil && current.startTime == identity.startTime && !current.exited, err
}

type codexProcesses map[processIdentity]*os.Process

func stopCodexGeneration(generation *os.Process, codexPath string, grace time.Duration) (bool, error) {
	var shutdownErr error
	active := make(codexProcesses)
	if err := generation.Signal(syscall.SIGSTOP); err != nil {
		shutdownErr = fmt.Errorf("could not stop trusted generation for Codex discovery: %w", err)
	} else {
		shutdownErr = active.interruptDescendants(generation, codexPath)
		// A fork already in flight may only exec the pinned Codex after the first scan.
		time.Sleep(codexRescanDelay)
		shutdownErr = errors.Join(shutdownErr, active.interruptDescendants(generation, codexPath))
		shutdownErr = errors.Join(shutdownErr, active.waitForExit(grace))
	}

	if err := generation.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
		shutdownErr = errors.Join(shutdownErr, fmt.Errorf("could not kill stopped trusted generation: %w", err))
	}
	// Recheck identity and exit state immediately before escalation. The stopped
	// Python parent can leave an already-exited Codex in the process table.
	killed := false
	for identity, process := range active {
		running, err := identity.running()
		if err != nil {
			shutdownErr = errors.Join(shutdownErr, fmt.Errorf("could not verify Codex identity %d before SIGKILL: %w", identity.pid, err))
			continue
		}
		if !running {
			continue
		}
		if err := process.Kill(); err == nil {
			killed = true
		} else if !errors.Is(err, os.ErrProcessDone) {
			shutdownErr = errors.Join(shutdownErr, fmt.Errorf("could not kill Codex process %d: %w", process.Pid, err))
		}
	}
	shutdownErr = errors.Join(shutdownErr, active.waitForExit(codexKillGrace))
	for _, process := range active {
		_ = process.Release()
	}
	if len(active) != 0 {
		shutdownErr = errors.Join(shutdownErr, errors.New("could not confirm Codex terminated after SIGKILL"))
	}
	return killed, shutdownErr
}

func (active codexProcesses) interruptDescendants(generation *os.Process, codexPath string) error {
	table, err := listProcesses(generation.Pid)
	if err != nil {
		return fmt.Errorf("could not scan for Codex descendants: %w", err)
	}
	// Wait may have reaped generation while the snapshot was being read. Do
	// not follow the tree of an unrelated process that reused its PID.
	if err := generation.Signal(syscall.Signal(0)); err != nil {
		return fmt.Errorf("trusted generation disappeared during Codex discovery: %w", err)
	}
	children := make(map[int][]processInfo)
	for _, process := range table {
		children[process.parentPID] = append(children[process.parentPID], process)
	}
	pending := []int{generation.Pid}
	visited := map[int]bool{generation.Pid: true}
	var interruptErr error
	for len(pending) > 0 {
		parent := pending[0]
		pending = pending[1:]
		for _, child := range children[parent] {
			if !visited[child.pid] {
				visited[child.pid] = true
				pending = append(pending, child.pid)
				interruptErr = errors.Join(interruptErr, active.interrupt(child, codexPath))
			}
		}
	}
	return interruptErr
}

func (active codexProcesses) interrupt(child processInfo, codexPath string) error {
	identity := processIdentity{pid: child.pid, startTime: child.startTime}
	if child.exited || active[identity] != nil {
		return nil
	}
	executable, err := processExecutable(child.pid)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("could not inspect descendant executable %d: %w", child.pid, err)
	}
	if executable != codexPath {
		return nil
	}
	process, err := os.FindProcess(child.pid)
	if err != nil {
		return fmt.Errorf("could not open Codex process %d: %w", child.pid, err)
	}
	running, err := identity.running()
	if !running {
		_ = process.Release()
		return err
	}
	active[identity] = process
	if err := process.Signal(syscall.SIGINT); err != nil && !errors.Is(err, os.ErrProcessDone) {
		return fmt.Errorf("could not interrupt Codex process %d: %w", process.Pid, err)
	}
	return nil
}

func (active codexProcesses) removeExited() error {
	var checkErr error
	for identity, process := range active {
		running, err := identity.running()
		if err != nil {
			checkErr = errors.Join(checkErr, fmt.Errorf("could not check Codex process %d: %w", identity.pid, err))
		} else if !running {
			_ = process.Release()
			delete(active, identity)
		}
	}
	return checkErr
}

func (active codexProcesses) waitForExit(grace time.Duration) error {
	deadline := time.NewTimer(grace)
	defer deadline.Stop()
	poll := time.NewTicker(codexExitPoll)
	defer poll.Stop()
	var checkErr error
	for len(active) > 0 {
		if err := active.removeExited(); err != nil {
			checkErr = err
		}
		if len(active) == 0 {
			break
		}
		select {
		case <-deadline.C:
			return checkErr
		case <-poll.C:
		}
	}
	return checkErr
}
