//go:build linux

package main

import (
	"errors"
	"os"
	"strconv"
	"strings"

	"golang.org/x/sys/unix"
)

func listProcesses(_ int) ([]processInfo, error) {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return nil, err
	}
	processes := make([]processInfo, 0, len(entries))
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
			return nil, err
		}
		processes = append(processes, process)
	}
	return processes, nil
}

func readProcess(pid int) (processInfo, error) {
	raw, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat")
	if errors.Is(err, unix.ESRCH) {
		return processInfo{}, os.ErrNotExist
	}
	if err != nil {
		return processInfo{}, err
	}
	stat := string(raw)
	// The parenthesized comm may itself contain spaces, newlines, and ')'.
	endComm := strings.LastIndexByte(stat, ')')
	if endComm < 0 {
		return processInfo{}, errors.New("could not parse Linux process stat")
	}
	fields := strings.Fields(stat[endComm+1:])
	// The remaining columns start at field 3 (state); starttime is field 22.
	if len(fields) < 20 {
		return processInfo{}, errors.New("could not parse Linux process stat")
	}
	parentPID, parentErr := strconv.Atoi(fields[1])
	startTime, startErr := strconv.ParseUint(fields[19], 10, 64)
	if parentErr != nil || startErr != nil {
		return processInfo{}, errors.New("could not parse Linux process identity")
	}
	return processInfo{
		pid:       pid,
		parentPID: parentPID,
		startTime: startTime,
		exited:    fields[0] == "Z" || fields[0] == "X" || fields[0] == "x",
	}, nil
}

func processExecutable(pid int) (string, error) {
	path, err := os.Readlink("/proc/" + strconv.Itoa(pid) + "/exe")
	if errors.Is(err, unix.ESRCH) {
		return "", os.ErrNotExist
	}
	return path, err
}
