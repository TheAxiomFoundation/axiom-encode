//go:build darwin

package main

import (
	"errors"
	"os"
	"unsafe"

	"golang.org/x/sys/unix"
)

const (
	darwinZombieState      = 5    // SZOMB, sys/proc.h
	procInfoCallListPIDs   = 1    // PROC_INFO_CALL_LISTPIDS
	procInfoCallPIDInfo    = 2    // PROC_INFO_CALL_PIDINFO
	procParentPIDOnly      = 6    // PROC_PPID_ONLY, sys/proc_info.h
	procPIDPathInfo        = 11   // PROC_PIDPATHINFO, sys/proc_info.h
	procPIDPathInfoMaxSize = 4096 // PROC_PIDPATHINFO_MAXSIZE, sys/proc_info.h
)

func listProcesses(rootPID int) ([]processInfo, error) {
	// Walk the kernel's child lists and confirm each parent in kern.proc.pid.
	// A restricted process can inspect its children even when kern.proc.all
	// is unavailable.
	parents := []int{rootPID}
	seen := map[int]bool{rootPID: true}
	var processes []processInfo
	for len(parents) > 0 {
		parent := parents[0]
		parents = parents[1:]
		children, err := darwinChildPIDs(parent)
		if err != nil {
			return nil, err
		}
		for _, pid := range children {
			if pid <= 0 || seen[int(pid)] {
				continue
			}
			process, err := readProcess(int(pid))
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			if err != nil {
				return nil, err
			}
			if process.parentPID == parent {
				seen[process.pid] = true
				processes = append(processes, process)
				if !process.exited {
					parents = append(parents, process.pid)
				}
			}
		}
	}
	return processes, nil
}

func darwinChildPIDs(parent int) ([]int32, error) {
	// The kernel reports bytes and may fill the buffer if more PIDs exist.
	const pidSize = unsafe.Sizeof(int32(0))
	for capacity := 32; ; capacity *= 2 {
		children := make([]int32, capacity)
		size := uintptr(len(children)) * pidSize
		n, _, errno := unix.Syscall6(unix.SYS_PROC_INFO,
			procInfoCallListPIDs, procParentPIDOnly, uintptr(parent), 0,
			uintptr(unsafe.Pointer(&children[0])), size)
		if errno != 0 {
			return nil, errno
		}
		if n < size {
			return children[:n/pidSize], nil
		}
	}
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
		startTime: uint64(row.Proc.P_starttime.Sec)*1_000_000 + uint64(row.Proc.P_starttime.Usec),
		exited:    row.Proc.P_stat == darwinZombieState,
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
	return unix.ByteSliceToString(path[:]), nil
}
