//go:build darwin || linux

package main

import (
	"errors"
	"fmt"
	"maps"
	"os"
	"os/exec"
	"os/signal"
	"runtime"
	"syscall"
	"time"

	"golang.org/x/sys/unix"
)

const (
	// Allow for both of Codex's 45-second shutdown waits, plus margin.
	codexShutdownGrace = 95 * time.Second
	codexRescanDelay   = time.Second
	codexKillGrace     = time.Second
	codexExitPoll      = 50 * time.Millisecond

	// Status 2 means an ordinary failure. A launched generation with
	// this status had its auth validated and published.
	codexFailureStatus = 2
	// Status 3 means a pre-launch interruption, or a verified clean
	// shutdown followed by successful validation and publication.
	codexInterruptedStatus = 3
	// Status 4 means auth is unknown after launch: shutdown was
	// unverified, or the auth could not be validated and published.
	codexUnknownStatus = 4
)

type codexInterruption struct {
	signal os.Signal
}

func (interrupted *codexInterruption) Error() string {
	return fmt.Sprintf("trusted generation interrupted by %s", interrupted.signal)
}

type unknownCodexAuth struct {
	err               error
	publicationUnsafe bool
}

func (unknown *unknownCodexAuth) Error() string {
	return fmt.Sprintf("Codex auth state is unknown: %v", unknown.err)
}

func (unknown *unknownCodexAuth) Unwrap() error { return unknown.err }

func (unknown *unknownCodexAuth) record(err error, publicationUnsafe bool) {
	if err != nil {
		unknown.err = errors.Join(unknown.err, err)
		unknown.publicationUnsafe = unknown.publicationUnsafe || publicationUnsafe
	}
}

var errCodexInterruptUnconfirmed = errors.New("could not confirm delivery of Codex SIGINT")

func supervisorExitStatus(err error) int {
	if err == nil {
		return 0
	}
	var unknown *unknownCodexAuth
	if errors.As(err, &unknown) {
		return codexUnknownStatus
	}
	var interrupted *codexInterruption
	if errors.As(err, &interrupted) {
		return codexInterruptedStatus
	}
	return codexFailureStatus
}

func pendingCodexInterruption(signals <-chan os.Signal) error {
	select {
	case sig := <-signals:
		return &codexInterruption{signal: sig}
	default:
		return nil
	}
}

func runCodexGeneration(command *exec.Cmd, codexPath string, signals <-chan os.Signal, grace time.Duration) (bool, error) {
	// An inherited ignored SIGCHLD can auto-reap the leader. Installing a
	// handler preserves the waitable child even if its launcher ignored SIGCHLD.
	childSignals := make(chan os.Signal, 1)
	signal.Notify(childSignals, syscall.SIGCHLD)
	defer signal.Stop(childSignals)
	group, err := startGenerationGroup(command, signals)
	if err != nil {
		return false, err
	}
	runErr := monitorCodexGeneration(group, group.leader.Pid, codexPath, signals, grace)
	// Wait must be the first operation that reaps the leader and must follow
	// the last group signal. The unreaped PID prevents group-ID reuse even
	// when the leader exits and its children are reparented.
	waitErr := command.Wait()
	if command.ProcessState == nil {
		return true, &unknownCodexAuth{
			err:               errors.Join(runErr, fmt.Errorf("could not reap trusted generation: %w", waitErr)),
			publicationUnsafe: true,
		}
	}
	if runErr != nil {
		return true, runErr
	}
	if waitErr != nil {
		return true, fmt.Errorf("trusted generation failed: %w", waitErr)
	}
	return true, nil
}

func startGenerationGroup(command *exec.Cmd, signals <-chan os.Signal) (generationGroup, error) {
	// A new session prevents unrelated processes in the supervisor's session
	// from joining the job's group. Its leader's PID is also the group ID.
	command.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := pendingCodexInterruption(signals); err != nil {
		return generationGroup{}, err
	}
	if err := command.Start(); err != nil {
		return generationGroup{}, errors.Join(pendingCodexInterruption(signals), fmt.Errorf("could not start trusted generation: %w", err))
	}
	return generationGroup{leader: command.Process}, nil
}

type processInfo struct {
	pid       int
	parentPID int
	groupID   int
	sessionID int
	startTime uint64
	exited    bool
	stopped   bool
}

type processIdentity struct {
	pid       int
	startTime uint64
}

func (process processInfo) identity() processIdentity {
	return processIdentity{pid: process.pid, startTime: process.startTime}
}

func generationProcessesFromTree(processes []processInfo, leaderPID int, known map[processIdentity]bool) []processInfo {
	// Follow private-session members across group changes. A remembered
	// tool can also have children after leaving the session and losing its
	// parent. Only the same PID and start time can root that subtree.
	children := make(map[int][]processInfo)
	pending := []int{leaderPID}
	seen := map[int]bool{leaderPID: true}
	var owned []processInfo
	for _, process := range processes {
		if !process.exited {
			children[process.parentPID] = append(children[process.parentPID], process)
		}
		if process.pid == leaderPID || process.groupID == leaderPID || process.sessionID == leaderPID || known[process.identity()] {
			owned = append(owned, process)
			if !seen[process.pid] && !process.exited {
				seen[process.pid] = true
				pending = append(pending, process.pid)
			}
		}
	}
	for len(pending) > 0 {
		parent := pending[0]
		pending = pending[1:]
		for _, child := range children[parent] {
			if !seen[child.pid] {
				seen[child.pid] = true
				owned = append(owned, child)
				pending = append(pending, child.pid)
			}
		}
	}
	return owned
}

type generationGroup struct {
	leader *os.Process
}

func (group generationGroup) leaderExited() (bool, error) {
	return processExitedWithoutReaping(group.leader.Pid)
}

func (group generationGroup) stopLeader() error {
	err := group.leader.Signal(syscall.SIGSTOP)
	if errors.Is(err, os.ErrProcessDone) || errors.Is(err, unix.ESRCH) {
		return nil
	}
	return err
}

func (group generationGroup) listProcesses() ([]processInfo, error) {
	return readProcessTable()
}

func (group generationGroup) executable(pid int) (string, error) {
	return processExecutable(pid)
}

func (group generationGroup) process(pid int) (processInfo, error) {
	return readProcess(pid)
}

func (group generationGroup) interrupt(process processInfo, codexPath string) error {
	return interruptGroupProcess(group.leader.Pid, process, codexPath)
}

func (group generationGroup) signal(sig syscall.Signal) error {
	pgid := group.leader.Pid
	if pgid <= 1 {
		return errors.New("invalid private generation group ID")
	}
	exited, err := group.leaderExited()
	if err != nil {
		guardErr := fmt.Errorf("generation leader is unverified; cannot signal its group: %w", err)
		if sig == syscall.SIGKILL && !errors.Is(err, unix.ECHILD) {
			return errors.Join(guardErr, group.leader.Kill())
		}
		return guardErr
	}
	err = unix.Kill(-pgid, sig)
	if runtime.GOOS == "darwin" && exited && err == unix.EPERM {
		// No leader fallback is needed. Leave the group errno intact for
		// the census check, distinct from a guard or fallback failure.
		return err
	}
	if sig == syscall.SIGKILL && err != nil && !errors.Is(err, unix.ESRCH) {
		// Ensure that Wait can reap our direct child even if the group signal
		// failed. The group error still makes shutdown unverified.
		return errors.Join(err, group.leader.Kill())
	}
	if errors.Is(err, unix.ESRCH) {
		return nil
	}
	return err
}

type codexGenerationGroup interface {
	leaderExited() (bool, error)
	stopLeader() error
	listProcesses() ([]processInfo, error)
	executable(int) (string, error)
	process(int) (processInfo, error)
	interrupt(processInfo, string) error
	signal(syscall.Signal) error
}

func monitorCodexGeneration(group codexGenerationGroup, leaderPID int, codexPath string, signals <-chan os.Signal, grace time.Duration) error {
	ticker := time.NewTicker(codexExitPoll)
	defer ticker.Stop()
	census := generationCensus{group: group, leaderPID: leaderPID}
	var shutdown unknownCodexAuth
	var interruption, observationErr error
	nextCensus := time.Now()
	for {
		exited, err := group.leaderExited()
		interruption = pendingCodexInterruption(signals)
		if err != nil || exited || interruption != nil {
			if err != nil {
				observationErr = fmt.Errorf("could not observe trusted generation exit: %w", err)
			}
			break
		}
		if !time.Now().Before(nextCensus) {
			// Remember owned identities while the bootstrap is still running.
			// An observed member may later leave the group and be reparented.
			_, err := census.scan()
			if shutdown.err == nil {
				shutdown.record(err, true)
			}
			nextCensus = time.Now().Add(codexRescanDelay)
		}
		select {
		case <-ticker.C:
			continue
		case sig := <-signals:
			interruption = &codexInterruption{signal: sig}
		}
		break
	}
	shutdown.record(observationErr, true)
	if errors.Is(observationErr, unix.ECHILD) {
		shutdown.record(interruption, true)
		return &shutdown
	}
	delivered := make(map[processIdentity]bool)
	if shutdown.err == nil {
		interruptCodexGeneration(&census, codexPath, grace, interruption != nil, delivered, &shutdown)
	}
	finishCodexGeneration(&census, codexPath, delivered, &shutdown)
	if interruption == nil {
		// The leader may have exited just as the signal arrived.
		interruption = pendingCodexInterruption(signals)
	}
	if shutdown.err != nil {
		shutdown.record(interruption, false)
		return &shutdown
	}
	return interruption
}

type generationCensus struct {
	group     codexGenerationGroup
	leaderPID int
	known     map[processIdentity]bool
}

func (census *generationCensus) scan() ([]processInfo, error) {
	table, err := census.group.listProcesses()
	if err != nil {
		err = fmt.Errorf("could not verify generation process census: %w", err)
	}
	var members []processInfo
	live := make(map[processIdentity]bool)
	leaderSeen := false
	for _, process := range generationProcessesFromTree(table, census.leaderPID, census.known) {
		if process.pid == census.leaderPID {
			leaderSeen = true
		}
		if process.groupID == census.leaderPID {
			members = append(members, process)
		}
		// Codex routinely starts tools in separate sessions. Track them by
		// identity without making them targets of private-group signals.
		if !process.exited && process.pid != census.leaderPID {
			live[process.identity()] = true
		}
	}
	if !leaderSeen {
		leader, checkErr := census.group.process(census.leaderPID)
		switch {
		case checkErr != nil:
			err = errors.Join(err, fmt.Errorf("could not verify generation leader omitted by census: %w", checkErr))
		case !leader.exited:
			err = errors.Join(err, errors.New("generation census omitted the live group leader"))
			if leader.groupID == census.leaderPID {
				members = append(members, leader)
			}
		}
	}
	for identity := range census.known {
		if live[identity] {
			continue
		}
		current, alive, checkErr := census.checkIdentity(identity)
		switch {
		case checkErr != nil:
			err = errors.Join(err, checkErr)
			live[identity] = true
		case alive:
			// Keep the identity even if the table missed it. A missing
			// private-group member also invalidates the signal census.
			if current.groupID == census.leaderPID {
				members = append(members, current)
				err = errors.Join(err, fmt.Errorf("generation census omitted live private group member %d", current.pid))
			}
			live[identity] = true
		}
	}
	census.known = live
	return members, err
}

func (census *generationCensus) checkIdentity(identity processIdentity) (processInfo, bool, error) {
	current, err := census.group.process(identity.pid)
	if errors.Is(err, os.ErrNotExist) {
		return processInfo{}, false, nil
	}
	if err != nil {
		return processInfo{}, false, fmt.Errorf("could not verify previously observed generation process %d: %w", identity.pid, err)
	}
	return current, !current.exited && current.identity() == identity, nil
}

func interruptCodexGeneration(
	census *generationCensus, codexPath string, grace time.Duration, stopLeader bool,
	delivered map[processIdentity]bool, shutdown *unknownCodexAuth,
) {
	if stopLeader {
		if err := stopGenerationLeader(census.group, census.leaderPID); err != nil {
			shutdown.record(err, true)
			return
		}
	}
	live, err := interruptPrivateCodex(census, codexPath, delivered)
	if err != nil {
		shutdown.record(err, true)
		return
	}
	if stopLeader || live {
		// An in-flight fork or existing helper may still exec Codex.
		time.Sleep(codexRescanDelay)
		if _, err := interruptPrivateCodex(census, codexPath, delivered); err != nil {
			shutdown.record(err, true)
			return
		}
	}
	deadline := time.Now().Add(grace)
	for len(delivered) > 0 {
		for identity := range delivered {
			process, err := census.group.process(identity.pid)
			switch {
			case errors.Is(err, os.ErrNotExist):
				delete(delivered, identity)
			case err != nil:
				shutdown.record(fmt.Errorf("could not check interrupted Codex process %d: %w", identity.pid, err), true)
				return
			case process.exited || process.identity() != identity:
				delete(delivered, identity)
			}
		}
		if len(delivered) > 0 && !waitForCodexPoll(deadline) {
			shutdown.record(errors.New("interrupted Codex processes remained at the end of the grace period"), false)
			return
		}
	}
}

func stopGenerationLeader(group codexGenerationGroup, leaderPID int) error {
	if err := group.stopLeader(); err != nil {
		return fmt.Errorf("could not stop trusted generation for Codex discovery: %w", err)
	}
	deadline := time.Now().Add(codexKillGrace)
	for {
		leader, err := group.process(leaderPID)
		if err != nil {
			return fmt.Errorf("could not verify that the generation leader stopped: %w", err)
		}
		if leader.groupID != leaderPID {
			return errors.New("generation leader left its private group")
		}
		if leader.stopped || leader.exited {
			return nil
		}
		if !waitForCodexPoll(deadline) {
			return errors.New("could not confirm that the generation leader stopped")
		}
	}
}

func interruptPrivateCodex(census *generationCensus, codexPath string, delivered map[processIdentity]bool) (bool, error) {
	members, err := census.scan()
	if err != nil {
		return false, err
	}
	live := false
	for _, process := range members {
		if process.pid == census.leaderPID || process.exited {
			continue
		}
		live = true
		identity := process.identity()
		if delivered[identity] {
			continue
		}
		pinned, err := runsPinnedCodex(census.group, process, codexPath)
		if err != nil {
			return false, err
		}
		if !pinned {
			continue
		}
		// The private session proves ownership even after reparenting.
		if err := census.group.interrupt(process, codexPath); err != nil {
			return false, fmt.Errorf("could not interrupt Codex process %d: %w", process.pid, err)
		}
		delivered[identity] = true
	}
	return live, nil
}

func runsPinnedCodex(group codexGenerationGroup, process processInfo, codexPath string) (bool, error) {
	executable, err := group.executable(process.pid)
	if errors.Is(err, os.ErrNotExist) {
		current, checkErr := group.process(process.pid)
		if errors.Is(checkErr, os.ErrNotExist) ||
			(checkErr == nil && (current.exited || current.identity() != process.identity())) {
			return false, nil
		}
	}
	if err != nil {
		return false, fmt.Errorf("could not inspect generation executable %d: %w", process.pid, err)
	}
	return executable == codexPath, nil
}

func finishCodexGeneration(census *generationCensus, codexPath string, delivered map[processIdentity]bool, shutdown *unknownCodexAuth) {
	// Freeze the whole group before the last census to close the fork/exec
	// race between classification and SIGKILL. A second stopped census
	// catches any child forked while the first census was being collected.
	members, err := waitForGenerationGroup(census, syscall.SIGSTOP)
	shutdown.record(err, true)
	for _, process := range members {
		if process.pid == census.leaderPID || process.exited {
			continue
		}
		pinned, err := runsPinnedCodex(census.group, process, codexPath)
		shutdown.record(err, true)
		if pinned {
			shutdown.record(fmt.Errorf("pinned Codex process %d remained at escalation", process.pid), !delivered[process.identity()])
		}
	}
	// This also kills ordinary helpers, reparented children, and members
	// hidden by a failed census. Always attempt it while the leader is owned.
	_, err = waitForGenerationGroup(census, syscall.SIGKILL)
	shutdown.record(err, true)
	shutdown.record(census.waitForKnownExit(), true)
}

func (census *generationCensus) waitForKnownExit() error {
	// Only the private group ID is reserved. Give other observed processes
	// one shared deadline to exit on their own, even after reparenting.
	deadline := time.Now().Add(codexKillGrace)
	for len(census.known) > 0 {
		var survivor processInfo
		var checkErr error
		for identity := range census.known {
			current, alive, err := census.checkIdentity(identity)
			switch {
			case err != nil:
				checkErr = errors.Join(checkErr, err)
			case alive:
				survivor = current
			default:
				delete(census.known, identity)
			}
		}
		if checkErr != nil {
			return checkErr
		}
		if len(census.known) > 0 && !waitForCodexPoll(deadline) {
			if survivor.groupID == census.leaderPID {
				return fmt.Errorf("private generation group member %d is still alive at final reconciliation", survivor.pid)
			}
			return fmt.Errorf("owned generation process %d is still alive outside the private generation group at final reconciliation", survivor.pid)
		}
	}
	return nil
}

func waitForGenerationGroup(census *generationCensus, sig syscall.Signal) ([]processInfo, error) {
	deadline := time.Now().Add(codexKillGrace)
	var previous map[processIdentity]bool
	var censusErr error
	for {
		signalErr := census.group.signal(sig)
		if signalErr != nil {
			// Darwin skips zombies when signalling a group. Only a direct
			// EPERM can be resolved by the census immediately below.
			checkExited := runtime.GOOS == "darwin" && signalErr == unix.EPERM
			signalErr = fmt.Errorf("could not send %s to private generation group: %w", sig, signalErr)
			if !checkExited {
				return nil, errors.Join(censusErr, signalErr)
			}
		}
		members, err := census.scan()
		if err != nil && censusErr == nil {
			censusErr = fmt.Errorf("could not verify private generation group after %s: %w", sig, err)
		}
		quiescent := true
		live := make(map[processIdentity]bool)
		for _, process := range members {
			if !process.exited {
				live[process.identity()] = true
				if !(sig == syscall.SIGSTOP && process.stopped) {
					quiescent = false
				}
			}
		}
		if signalErr != nil && (err != nil || len(live) != 0) {
			return nil, errors.Join(censusErr, signalErr)
		}
		if quiescent && previous != nil && maps.Equal(live, previous) {
			return members, censusErr
		}
		previous = nil
		if quiescent {
			previous = live
		}
		if !waitForCodexPoll(deadline) {
			return members, errors.Join(censusErr, fmt.Errorf("could not confirm private generation group settled after %s", sig))
		}
	}
}

func waitForCodexPoll(deadline time.Time) bool {
	remaining := time.Until(deadline)
	if remaining <= 0 {
		return false
	}
	time.Sleep(min(remaining, codexExitPoll))
	return true
}
