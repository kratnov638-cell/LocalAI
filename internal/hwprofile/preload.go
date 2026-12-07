package hwprofile

import "fmt"

const (
	preloadReserveMinimum = uint64(4 << 30)
	preloadThirtyTwoGiB   = uint64(32 << 30)
	preloadModelLimit32   = uint64(20 << 30)
)

// PreloadDecisionFor reports whether a file-backed model can be warmed into
// the system file cache while preserving memory for Windows, the runtime and
// inference working buffers. The 32 GiB class has an explicit 20 GiB model
// ceiling; larger-memory systems are limited by currently available RAM.
func PreloadDecisionFor(totalRAM, availableRAM, modelBytes uint64) (bool, string) {
	if totalRAM == 0 || availableRAM == 0 {
		return false, "physical-memory information is unavailable"
	}
	if modelBytes == 0 {
		return false, "model file size is zero"
	}
	if totalRAM <= preloadThirtyTwoGiB && modelBytes > preloadModelLimit32 {
		return false, fmt.Sprintf("model is larger than the 20 GiB preload limit for a 32 GiB system (%.2f GiB)", float64(modelBytes)/(1<<30))
	}
	reserve := totalRAM / 16
	if reserve < preloadReserveMinimum {
		reserve = preloadReserveMinimum
	}
	if availableRAM < modelBytes || availableRAM-modelBytes < reserve {
		return false, fmt.Sprintf("insufficient available RAM: model %.2f GiB, available %.2f GiB, reserve %.2f GiB", float64(modelBytes)/(1<<30), float64(availableRAM)/(1<<30), float64(reserve)/(1<<30))
	}
	return true, "model fits the preload budget"
}

// ShouldPreloadModel applies the policy to the current host's physical memory.
func ShouldPreloadModel(modelBytes uint64) (bool, string) {
	total, available := memoryStatus()
	return PreloadDecisionFor(total, available, modelBytes)
}
