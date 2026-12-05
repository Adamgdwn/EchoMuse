package client

import (
	"testing"

	"github.com/wilbowes/EchoMuse/internal/wakeword/ort"
)

type supplementalPreset struct {
	scores [5]float32
	next   int
}

func (s *supplementalPreset) Prob(chunk []float32) (float32, error) {
	p := s.scores[s.next]
	s.next = (s.next + 1) % len(s.scores)
	return p, nil
}

func TestSupplementalFollowUpRequiresAQuietReferenceAndSustainedSpeech(t *testing.T) {
	const threshold = 0.01585
	var samples [5 * ort.FollowUpVADChunk]float32
	scorer := &supplementalPreset{scores: [5]float32{0.01, 0.92, 0.94, 0.91, 0.24}}
	gate := &followUpGate{scorer: scorer}
	if gate.confirms(samples[:], 0.012, threshold) {
		t.Fatal("opened without a room noise reference")
	}
	scorer.scores = [5]float32{}
	for i := 0; i < 6; i++ {
		gate.confirms(samples[:], 0.0058, threshold)
	}
	scorer.scores = [5]float32{0.81, 0.10, 0.9, 0.1, 0.92}
	if gate.confirms(samples[:], 0.012, threshold) {
		t.Fatal("opened on isolated probabilities")
	}
	scorer.scores = [5]float32{0.01, 0.92, 0.94, 0.91, 0.24}
	if gate.confirms(samples[:], 0.008, threshold) {
		t.Fatal("opened below the required rise over room noise")
	}
	if !gate.confirms(samples[:], 0.012, threshold) {
		t.Fatal("missed sustained speech above room noise")
	}
}
