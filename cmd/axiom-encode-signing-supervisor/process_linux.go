//go:build linux

package main

import (
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"

	"golang.org/x/sys/unix"
)

func processExitedWithoutReaping(pid int) (bool, error) {
	for {
		var info unix.Siginfo
		err := unix.Waitid(unix.P_PID, pid, &info, unix.WEXITED|unix.WNOWAIT|unix.WNOHANG, nil)
		if !errors.Is(err, unix.EINTR) {
			return info.Signo != 0, err
		}
	}
}

func listGenerationProcesses(leaderPID int) ([]processInfo, error) {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return nil, err
	}
	var processes []processInfo
	var scanErr error
	for _, entry := range entries {
		pid, err := strconv.Atoi(entry.Name())
		if err != nil || pid <= 0 {
			continue
		}
		process, err := readProcess(pid)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			scanErr = errors.Join(scanErr, fmt.Errorf("could not inspect possible generation process %d: %w", pid, err))
			continue
		}
		processes = append(processes, process)
	}
	return generationProcessesFromTree(processes, leaderPID), scanErr
}

func readProcess(pid int) (processInfo, error) {
	raw, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat")
	if errors.Is(err, unix.ESRCH) {
		return processInfo{}, os.ErrNotExist
	}
	if err != nil {
		return processInfo{}, err
	}
	return parseLinuxProcessStat(pid, string(raw))
}

func parseLinuxProcessStat(pid int, stat string) (processInfo, error) {
	// The parenthesized comm may itself contain spaces, newlines, and ')'.
	prefix := strconv.Itoa(pid) + " ("
	endComm := strings.LastIndexByte(stat, ')')
	if !strings.HasPrefix(stat, prefix) || endComm < len(prefix) {
		return processInfo{}, errors.New("could not parse Linux process stat")
	}
	fields := strings.Fields(stat[endComm+1:])
	// The remaining columns start at field 3 (state); starttime is field 22.
	if len(fields) < 20 {
		return processInfo{}, errors.New("could not parse Linux process stat")
	}
	parentPID, parentErr := strconv.Atoi(fields[1])
	groupID, groupErr := strconv.Atoi(fields[2])
	sessionID, sessionErr := strconv.Atoi(fields[3])
	startTime, startErr := strconv.ParseUint(fields[19], 10, 64)
	if parentErr != nil || groupErr != nil || sessionErr != nil || startErr != nil {
		return processInfo{}, errors.New("could not parse Linux process identity")
	}
	return processInfo{
		pid:       pid,
		parentPID: parentPID,
		groupID:   groupID,
		sessionID: sessionID,
		startTime: startTime,
		exited:    fields[0] == "Z" || fields[0] == "X" || fields[0] == "x",
		stopped:   fields[0] == "T",
	}, nil
}

func processExecutable(pid int) (string, error) {
	procPath := "/proc/" + strconv.Itoa(pid) + "/exe"
	path, err := os.Readlink(procPath)
	if errors.Is(err, unix.ESRCH) {
		return "", os.ErrNotExist
	}
	if err != nil || !strings.HasSuffix(path, " (deleted)") {
		return path, err
	}
	// Distinguish the procfs deletion marker from a literal filename suffix.
	var stat unix.Stat_t
	if err := unix.Stat(procPath, &stat); err != nil {
		if errors.Is(err, unix.ESRCH) {
			return "", os.ErrNotExist
		}
		return "", err
	}
	if stat.Nlink != 0 {
		return "", errors.New("could not distinguish a deleted executable path from a literal suffix")
	}
	return strings.TrimSuffix(path, " (deleted)"), nil
}

func interruptGroupProcess(groupID int, process processInfo, codexPath string) error {
	fd, err := unix.PidfdOpen(process.pid, 0)
	if errors.Is(err, unix.ESRCH) {
		return errCodexInterruptUnconfirmed
	}
	if err != nil {
		return err
	}
	defer unix.Close(fd)
	// Recheck after opening the handle. Only an owned group member running
	// the pinned executable can be signalled through this stable handle.
	current, err := readProcess(process.pid)
	if errors.Is(err, os.ErrNotExist) {
		return errCodexInterruptUnconfirmed
	}
	if err != nil {
		return err
	}
	if !isPrivateInterruptTarget(current, process, groupID) {
		return errCodexInterruptUnconfirmed
	}
	executable, err := processExecutable(process.pid)
	if errors.Is(err, os.ErrNotExist) {
		return errCodexInterruptUnconfirmed
	}
	if err != nil {
		return err
	}
	if executable != codexPath {
		return errCodexInterruptUnconfirmed
	}
	current, err = readProcess(process.pid)
	if errors.Is(err, os.ErrNotExist) {
		return errCodexInterruptUnconfirmed
	}
	if err != nil {
		return err
	}
	if !isPrivateInterruptTarget(current, process, groupID) {
		return errCodexInterruptUnconfirmed
	}
	err = unix.PidfdSendSignal(fd, unix.SIGINT, nil, 0)
	if errors.Is(err, unix.ESRCH) {
		return errCodexInterruptUnconfirmed
	}
	return err
}

func isPrivateInterruptTarget(current, observed processInfo, groupID int) bool {
	return !current.exited && current.pid != groupID && current.groupID == groupID &&
		current.sessionID == groupID && current.identity() == observed.identity()
}
