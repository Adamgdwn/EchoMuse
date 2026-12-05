package client

import (
	"log"
	"os"
	"path/filepath"
	"slices"

	"github.com/wilbowes/EchoMuse/internal/wakeword/ort"
	"github.com/wilbowes/EchoMuse/internal/wakeword/shadow"
)

const followUpSileroModel = "silero_follow_up.onnx"
const supplementalConfidence = 0.8
const supplementalDeviceRatio = 0.45
const supplementalAmbientRatio = 1.5
const supplementalQuietProbability = 0.12
const supplementalVotes = 3
const supplementalQuietMinimum = 4

// followUpGate needs a sustained model score and a rise over the local ambient
// level before audio leaves the device. It lives only for one follow-up.
type followUpGate struct {
	scorer speechScorer
	quiet  [8]float64
	count  int
	next   int
}

func (d *DataClient) newFollowUpGate() *followUpGate {
	d.vadMu.Lock()
	defer d.vadMu.Unlock()
	if v := d.followUpVAD; v != nil {
		return &followUpGate{scorer: v.Stream()}
	}
	if d.followUpVADErr != "" {
		return nil
	}
	dir := shadow.Dir()
	model := filepath.Join(dir, followUpSileroModel)
	if _, err := os.Stat(model); err != nil {
		return nil
	}
	rt, err := ort.Open(filepath.Join(dir, "libonnxruntime.so"))
	if err == nil {
		d.followUpVAD, err = rt.NewFollowUpVAD(model, ort.DefaultOptions())
	}
	if err != nil {
		d.followUpVADErr = err.Error()
		log.Printf("[data] supplemental follow-up detector unavailable: %v", err)
		return nil
	}
	log.Print("[data] Speech gate: supplemental follow-up model loaded")
	return &followUpGate{scorer: d.followUpVAD.Stream()}
}

func (g *followUpGate) confirms(samples []float32, rms, threshold float64) bool {
	if g.scorer == nil || len(samples) < 5*ort.FollowUpVADChunk {
		return false
	}
	run := 0
	var peak float32
	confirmed := false
	for len(samples) >= ort.FollowUpVADChunk {
		p, err := g.scorer.Prob(samples[:ort.FollowUpVADChunk])
		if err != nil {
			log.Printf("[data] supplemental follow-up detector failed: %v", err)
			g.scorer = nil
			return false
		}
		peak = max(peak, p)
		if p >= supplementalConfidence {
			run++
			confirmed = confirmed || run >= supplementalVotes
		} else {
			run = 0
		}
		samples = samples[ort.FollowUpVADChunk:]
	}
	if confirmed && g.count >= supplementalQuietMinimum {
		recent := g.quiet
		slices.Sort(recent[:g.count])
		mid := g.count / 2
		ambient := (recent[mid] + recent[(g.count-1)/2]) / 2
		return rms >= max(supplementalDeviceRatio*threshold, supplementalAmbientRatio*ambient)
	}
	if peak < supplementalQuietProbability {
		g.quiet[g.next] = min(rms, threshold)
		g.next = (g.next + 1) % len(g.quiet)
		g.count = min(g.count+1, len(g.quiet))
	}
	return false
}
