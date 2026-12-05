package ort

/*
#include "shim.h"
*/
import "C"

import "fmt"

// FollowUpVADChunk is the samples per Silero v6 step at 16 kHz.
const FollowUpVADChunk = 512
const followUpVADContext = 64
const followUpVADState = 256

// FollowUpVAD is a shared session for the optional Silero v6 detector.
type FollowUpVAD struct {
	md *model
}

func (r *Runtime) NewFollowUpVAD(path string, o Options) (*FollowUpVAD, error) {
	md, err := r.load(path, "follow-up-vad", o)
	if err != nil {
		return nil, err
	}
	return &FollowUpVAD{md: md}, nil
}

// Close releases a session after its streams have finished.
func (v *FollowUpVAD) Close() { C.em_model_free(&v.md.m) }

func (v *FollowUpVAD) Stream() *FollowUpVADStream { return &FollowUpVADStream{v: v} }

// FollowUpVADStream carries the recurrent state and prefix between model steps.
type FollowUpVADStream struct {
	v     *FollowUpVAD
	input [FollowUpVADChunk + followUpVADContext]float32
	state [followUpVADState]float32
}

// Prob scores one complete chunk.
func (s *FollowUpVADStream) Prob(chunk []float32) (float32, error) {
	if len(chunk) != FollowUpVADChunk {
		return 0, fmt.Errorf("ort: follow-up VAD requires %d samples", FollowUpVADChunk)
	}
	copy(s.input[followUpVADContext:], chunk)
	var score C.float
	err := goErr(C.em_follow_up_vad_run(&s.v.md.m, (*C.float)(&s.input[0]),
		(*C.float)(&s.state[0]), &score))
	if err != nil {
		return 0, fmt.Errorf("ort: run follow-up VAD: %w", err)
	}
	copy(s.input[:followUpVADContext], chunk[FollowUpVADChunk-followUpVADContext:])
	return float32(score), nil
}
