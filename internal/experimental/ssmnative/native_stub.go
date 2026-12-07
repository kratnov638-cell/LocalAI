//go:build !windows || !amd64

// Package ssmnative is an opt-in native SSM candidate available on Windows amd64.
package ssmnative

import "errors"

var errUnavailable = errors.New("native SSM candidate is available only on Windows amd64")

func Status() error { return errUnavailable }

func UpdateRange(state, qv, kv, v, beta, factors, core, predicted, delta []float32,
	headCount, headStart, headEnd, keyDim, valueDim int) error {
	return errUnavailable
}
