package gguf

import (
	"errors"
	"os"
	"runtime"
	"time"
)

// PreloadStats describes a sequential page-in of the complete GGUF mapping.
// This warms file-backed pages; Windows may still trim them under memory
// pressure, so it is not a permanent page-lock guarantee.
type PreloadStats struct {
	Bytes    uint64
	Pages    uint64
	Checksum uint64
	Elapsed  time.Duration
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
