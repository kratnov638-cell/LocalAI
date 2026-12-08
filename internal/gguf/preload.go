package gguf

import (
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"runtime"
	"time"
)

// PreloadStats reports the amount of GGUF data loaded and elapsed time.
type PreloadStats struct {
	Bytes    uint64
	Pages    uint64
	Checksum uint64
	Elapsed  time.Duration
}

// LoadIntoRAM copies the complete GGUF file into a process-owned byte slice.
// Once it succeeds, tensor access uses this resident buffer and never falls
// back to mmap or file reads. The OS may still page process memory under severe
// memory pressure; this is not a VirtualLock guarantee.
func (g *File) LoadIntoRAM(progress func(done, total uint64)) (PreloadStats, error) {
	started := time.Now()
	g.packedMu.Lock()
	defer g.packedMu.Unlock()
	if g.file == nil {
		return PreloadStats{}, errors.New("GGUF file is closed")
	}
	if g.size <= 0 || uint64(g.size) > uint64(math.MaxInt) {
		return PreloadStats{}, errors.New("GGUF file size is invalid or exceeds addressable RAM")
	}
	if g.resident != nil {
		return PreloadStats{Bytes: uint64(len(g.resident)), Elapsed: time.Since(started)}, nil
	}
	resident := make([]byte, int(g.size))
	const chunkSize = 256 << 20
	var stats PreloadStats
	for offset := int64(0); offset < g.size; {
		count := int64(chunkSize)
		if remaining := g.size - offset; remaining < count {
			count = remaining
		}
		chunk := resident[int(offset):int(offset+count)]
		read, err := io.ReadFull(io.NewSectionReader(g.file, offset, count), chunk)
		if err != nil {
			return PreloadStats{}, fmt.Errorf("read GGUF into RAM at byte %d: %w", offset+int64(read), err)
		}
		offset += count
		if progress != nil {
			progress(uint64(offset), uint64(g.size))
		}
	}
	g.resident = resident
	stats.Bytes = uint64(len(resident))
	stats.Pages = (stats.Bytes + uint64(os.Getpagesize()) - 1) / uint64(os.Getpagesize())
	runtime.KeepAlive(g.resident)
	stats.Elapsed = time.Since(started)
	return stats, nil
}

// Size returns the GGUF file size in bytes.
func (g *File) Size() uint64 {
	if g.size <= 0 {
		return 0
	}
	return uint64(g.size)
}

// PreloadMapped maps the file if necessary and touches one byte per OS page in
// ascending order. It intentionally keeps zero-copy mmap-backed tensor access
// and does not allocate a second model-sized Go heap buffer.
func (g *File) PreloadMapped(progress func(done, total uint64)) (PreloadStats, error) {
	started := time.Now()
	g.packedMu.Lock()
	defer g.packedMu.Unlock()
	if g.file == nil {
		return PreloadStats{}, errors.New("GGUF file is closed")
	}
	if !g.mapAttempted {
		g.mapAttempted = true
		mapped, unmap, err := mapFile(g.file, g.size)
		if err != nil {
			return PreloadStats{}, err
		}
		g.mapped, g.unmap = mapped, unmap
	}
	if len(g.mapped) == 0 {
		return PreloadStats{}, errors.New("GGUF memory mapping is unavailable")
	}
	pageSize := os.Getpagesize()
	if pageSize < 1 {
		pageSize = 4096
	}
	var stats PreloadStats
	nextReport := uint64(1 << 30)
	for offset := 0; offset < len(g.mapped); offset += pageSize {
		stats.Checksum += uint64(g.mapped[offset])
		stats.Pages++
		if progress != nil && uint64(offset) >= nextReport {
			progress(uint64(offset), uint64(len(g.mapped)))
			nextReport = uint64(offset) + (1 << 30)
		}
	}
	stats.Bytes = uint64(len(g.mapped))
	if progress != nil {
		progress(stats.Bytes, stats.Bytes)
	}
	runtime.KeepAlive(g.mapped)
	stats.Elapsed = time.Since(started)
	return stats, nil
}
