//go:build windows && amd64

package hwprofile

import (
	"encoding/binary"
	"testing"
)

func TestParseGroupMasksUsesGroupRelationshipLayout(t *testing.T) {
	const recordSize = 32 + 2*48
	data := make([]byte, recordSize)
	binary.LittleEndian.PutUint32(data[0:4], relationGroup)
	binary.LittleEndian.PutUint32(data[4:8], recordSize)
	binary.LittleEndian.PutUint16(data[8:10], 2)  // MaximumGroupCount
	binary.LittleEndian.PutUint16(data[10:12], 2) // ActiveGroupCount
	binary.LittleEndian.PutUint64(data[32+40:32+48], 0xFFFF_FFFF_FFFF_FFFF)
	binary.LittleEndian.PutUint64(data[32+48+40:32+48+48], 0xFFFF)

	groups := parseGroupMasks(data)
	if len(groups) != 2 || groups[0] != (groupMask{group: 0, mask: ^uint64(0)}) || groups[1] != (groupMask{group: 1, mask: 0xFFFF}) {
		t.Fatalf("parsed groups=%+v", groups)
	}
}
