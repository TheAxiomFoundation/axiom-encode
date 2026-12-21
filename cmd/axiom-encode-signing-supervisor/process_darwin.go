//go:build darwin

package main

import (
	"errors"
	"fmt"
	"os"
	"unsafe"

	"golang.org/x/sys/unix"
)

const (
	darwinStoppedState     = 4    // SSTOP, sys/proc.h
	darwinZombieState      = 5    // SZOMB, sys/proc.h
	procInfoCallPIDInfo    = 2    // PROC_INFO_CALL_PIDINFO
	procPIDPathInfo        = 11   // PROC_PIDPATHINFO, sys/proc_info.h
	procPIDPathInfoMaxSize = 4096 // PROC_PIDPATHINFO_MAXSIZE, sys/proc_info.h
)

func processExitedWithoutReaping(pid int) (bool, error) {
	// kern.proc.pid reports the zombie state of our still-unreaped child.
	process, err := readProcess(pid)
	if errors.Is(err, os.ErrNotExist) || (err == nil && process.parentPID != os.Getpid()) {
		return false, unix.ECHILD
	}
	return process.exited, err
}

func readProcessTable() ([]processInfo, error) {
	// A private-session member can change groups and lose its parent
	// between censuses. Neither a group list nor a parent walk can find
	// it then. Take the parent links from one table and check live SIDs.
	rows, err := unix.SysctlKinfoProcSlice("kern.proc.all")
	if err != nil {
		return nil, err
	}
	processes := make([]processInfo, 0, len(rows))
	var scanErr error
	for _, row := range rows {
		if row.Proc.P_pid <= 0 {
			continue
		}
		process, err := darwinProcessInfo(row)
		if err != nil {
			scanErr = errors.Join(scanErr, err)
		}
		processes = append(processes, process)
	}
	return processes, scanErr
}

func readProcess(pid int) (processInfo, error) {
	rows, err := unix.SysctlKinfoProcSlice("kern.proc.pid", pid)
	if errors.Is(err, unix.ESRCH) {
		return processInfo{}, os.ErrNotExist
	}
	if err != nil {
		return processInfo{}, err
	}
	if len(rows) == 0 {
		return processInfo{}, os.ErrNotExist
	}
	if len(rows) != 1 || int(rows[0].Proc.P_pid) != pid {
		return processInfo{}, errors.New("kern.proc.pid returned an unexpected process identity")
	}
	return darwinProcessInfo(rows[0])
}

func darwinProcessInfo(row unix.KinfoProc) (processInfo, error) {
	process := processInfo{
		pid:       int(row.Proc.P_pid),
		parentPID: int(row.Eproc.Ppid),
		groupID:   int(row.Eproc.Pgid),
		startTime: uint64(row.Proc.P_starttime.Sec)*1_000_000 + uint64(row.Proc.P_starttime.Usec),
		exited:    row.Proc.P_stat == darwinZombieState,
		stopped:   row.Proc.P_stat == darwinStoppedState,
	}
	if !process.exited {
		sid, err := unix.Getsid(process.pid)
		if errors.Is(err, unix.ESRCH) {
			// The process exited after the snapshot. Keep its parent link
			// for descendants and let the next identity check confirm exit.
			return process, nil
		}
		if err != nil {
			return process, fmt.Errorf("could not inspect session of process %d: %w", process.pid, err)
		}
		process.sessionID = sid
	}
	return process, nil
}

func processExecutable(pid int) (string, error) {
	// Read the executable vnode path through the same kernel call as
	// proc_pidpath. kern.proc.pid exposes identity and ancestry only.
	var path [procPIDPathInfoMaxSize]byte
	_, _, errno := unix.Syscall6(unix.SYS_PROC_INFO,
		procInfoCallPIDInfo, uintptr(pid), procPIDPathInfo, 0,
		uintptr(unsafe.Pointer(&path[0])), uintptr(len(path)))
	if errno == unix.ESRCH {
		return "", os.ErrNotExist
	}
	if errno != 0 {
		return "", errno
	}
	executable := unix.ByteSliceToString(path[:])
	if executable == "" {
		return "", errors.New("Darwin returned an empty executable path")
	}
	return executable, nil
}

func interruptGroupProcess(_ int, _ processInfo, _ string) error {
	// Darwin's PID-based kill cannot bind a signal to the process identity
	// read by sysctl. Fail closed and use the reserved private group for
	// escalation until an identity-bound Darwin signal path is available.
	return fmt.Errorf("%w: identity-bound Codex SIGINT is unavailable on Darwin", errCodexInterruptUnconfirmed)
}
