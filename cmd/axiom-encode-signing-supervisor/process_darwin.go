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
	procInfoCallListPIDs   = 1    // PROC_INFO_CALL_LISTPIDS
	procInfoCallPIDInfo    = 2    // PROC_INFO_CALL_PIDINFO
	procPgrpOnly           = 2    // PROC_PGRP_ONLY, sys/proc_info.h
	procParentPIDOnly      = 6    // PROC_PPID_ONLY, sys/proc_info.h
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

func listGenerationProcesses(leaderPID int) ([]processInfo, error) {
	pids, scanErr := darwinProcessPIDs(procPgrpOnly, leaderPID)
	processes := make(map[int]processInfo)
	parents := []int{leaderPID}
	seen := map[int]bool{leaderPID: true}
	observe := func(process processInfo) {
		if previous, ok := processes[process.pid]; ok && previous.identity() != process.identity() {
			scanErr = errors.Join(scanErr, fmt.Errorf("generation process %d changed identity during census", process.pid))
		}
		processes[process.pid] = process
		if !seen[process.pid] && !process.exited {
			seen[process.pid] = true
			parents = append(parents, process.pid)
		}
	}
	for _, pid := range pids {
		if pid <= 0 {
			continue
		}
		process, err := readProcess(int(pid))
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			scanErr = errors.Join(scanErr, err)
			continue
		}
		if process.groupID == leaderPID {
			observe(process)
		} else if !process.exited {
			scanErr = errors.Join(scanErr, fmt.Errorf("generation PID %d changed groups before verification", pid))
		}
	}
	// Also walk the full parent tree, with both the leader and reparented
	// group members as roots. A child may have entered a different group.
	for len(parents) > 0 {
		parent := parents[0]
		parents = parents[1:]
		children, err := darwinProcessPIDs(procParentPIDOnly, parent)
		if err != nil {
			scanErr = errors.Join(scanErr, fmt.Errorf("could not list children of generation process %d: %w", parent, err))
		}
		for _, pid := range children {
			if pid <= 0 {
				continue
			}
			process, err := readProcess(int(pid))
			switch {
			case errors.Is(err, os.ErrNotExist):
			case err != nil:
				scanErr = errors.Join(scanErr, fmt.Errorf("could not verify generation child %d: %w", pid, err))
			case process.parentPID == parent || process.groupID == leaderPID:
				observe(process)
			case !process.exited:
				scanErr = errors.Join(scanErr, fmt.Errorf("could not verify ownership of listed generation child %d", pid))
			}
		}
	}
	result := make([]processInfo, 0, len(processes))
	for _, process := range processes {
		result = append(result, process)
	}
	return result, scanErr
}

func darwinProcessPIDs(filter, id int) ([]int32, error) {
	// The kernel reports bytes and may fill the buffer if more PIDs exist.
	const pidSize = unsafe.Sizeof(int32(0))
	for capacity := 32; capacity <= 1<<20; capacity *= 2 {
		pids := make([]int32, capacity)
		size := uintptr(len(pids)) * pidSize
		n, _, errno := unix.Syscall6(unix.SYS_PROC_INFO,
			procInfoCallListPIDs, uintptr(filter), uintptr(id), 0,
			uintptr(unsafe.Pointer(&pids[0])), size)
		if errno != 0 {
			return nil, errno
		}
		if n < size {
			if n%pidSize != 0 {
				return nil, errors.New("Darwin returned a partial generation PID")
			}
			return pids[:n/pidSize], nil
		}
	}
	return nil, errors.New("Darwin generation PID list did not fit")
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
	row := rows[0]
	return processInfo{
		pid:       pid,
		parentPID: int(row.Eproc.Ppid),
		groupID:   int(row.Eproc.Pgid),
		startTime: uint64(row.Proc.P_starttime.Sec)*1_000_000 + uint64(row.Proc.P_starttime.Usec),
		exited:    row.Proc.P_stat == darwinZombieState,
		stopped:   row.Proc.P_stat == darwinStoppedState,
	}, nil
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
