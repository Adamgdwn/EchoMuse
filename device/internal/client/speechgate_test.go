package client

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/wilbowes/EchoMuse/internal/aec"
	"github.com/wilbowes/EchoMuse/internal/config"
	"github.com/wilbowes/EchoMuse/pkg/board"
)

// The fake mic is loud and patterned, which the RMS threshold calls speech —
// the same mistake it makes on music residue. These pin that a turn gated by
// a model which hears no speech ends on the no-speech timeout without sending
// audio, and one that hears speech streams.

type fixedScorer float32

func (f fixedScorer) Prob([]float32) (float32, error) { return float32(f), nil }

type followUpScorer struct {
	speech atomic.Bool
	frames atomic.Int64
}

func (s *followUpScorer) Prob([]float32) (float32, error) {
	s.frames.Add(1)
	if s.speech.Load() {
		return 0.9, nil
	}
	return 0.03, nil
}

// recordSink is a WebSocket server that keeps the first byte of every frame
// and, for mic frames (0x01 + seq), the first payload byte.
type recordSink struct {
	mu     sync.Mutex
	audio  int
	noSpch bool
}

func (r *recordSink) counts() (int, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.audio, r.noSpch
}

func dialRecordingWS(t *testing.T) (*websocket.Conn, *recordSink, func()) {
	t.Helper()
	sink := &recordSink{}
	up := websocket.Upgrader{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		c, err := up.Upgrade(w, req, nil)
		if err != nil {
			return
		}
		for {
			_, msg, err := c.ReadMessage()
			if err != nil {
				return
			}
			if len(msg) < 4 || msg[0] != frameTypeMic {
				continue
			}
			sink.mu.Lock()
			if len(msg) == 4 && msg[3] == frameTypeNoSpeechTimeout {
				sink.noSpch = true
			} else {
				sink.audio++
			}
			sink.mu.Unlock()
		}
	}))
	conn, _, err := websocket.DefaultDialer.Dial("ws://"+strings.TrimPrefix(srv.URL, "http://"), nil)
	if err != nil {
		srv.Close()
		t.Fatal(err)
	}
	return conn, sink, func() {
		conn.Close()
		srv.Close()
	}
}

func runTurn(t *testing.T, scorer speechScorer, useScorer bool) (audio int, noSpeech bool) {
	t.Helper()
	noSpeechTimeoutForTest = 300 * time.Millisecond
	defer func() { noSpeechTimeoutForTest = 0 }()

	conn, sink, cleanup := dialRecordingWS(t)
	defer cleanup()

	mic := newFanoutMic()
	defer mic.close()
	d := NewDataClient("gate-test", mic, nil, aec.New(board.BiscuitMics().NumMics()))
	if useScorer {
		d.newSpeechStream = func() speechScorer { return scorer }
	} else {
		d.newSpeechStream = func() speechScorer { return nil }
	}
	d.connMu.Lock()
	d.conn = conn
	d.connMu.Unlock()

	d.StartMic(true)
	time.Sleep(700 * time.Millisecond)
	d.StopMic()
	time.Sleep(50 * time.Millisecond)
	return sink.counts()
}

func TestRMSCallsTheFakeMicSpeech(t *testing.T) {
	// The control: without this the other two prove nothing.
	audio, noSpeech := runTurn(t, nil, false)
	if audio == 0 || noSpeech {
		t.Fatalf("RMS gate should open on the fake mic: audio=%d noSpeech=%v", audio, noSpeech)
	}
}

func TestATurnTheModelHearsNoSpeechInSendsNothing(t *testing.T) {
	audio, noSpeech := runTurn(t, fixedScorer(0.03), true)
	if audio != 0 {
		t.Fatalf("sent %d audio frames for a turn with no speech", audio)
	}
	if !noSpeech {
		t.Fatal("the turn must end on the no-speech timeout")
	}
}

func TestATurnTheModelHearsSpeechInStreams(t *testing.T) {
	audio, noSpeech := runTurn(t, fixedScorer(0.9), true)
	if audio == 0 || noSpeech {
		t.Fatalf("speech must open the gate: audio=%d noSpeech=%v", audio, noSpeech)
	}
}

func TestFollowUpLocksBeamOnlyAfterSpeech(t *testing.T) {
	cfg := config.Get()
	previous := cfg.Snapshot()
	enabled, centre := true, 0
	cfg.Apply(config.ConfigMessage{BeamformingEnabled: &enabled, WakeMic: &centre})
	defer cfg.Apply(config.ConfigMessage{BeamformingEnabled: previous.BeamformingEnabled, WakeMic: previous.WakeMic})

	conn, sink, cleanup := dialRecordingWS(t)
	defer cleanup()
	mic := newFanoutMic()
	defer mic.close()
	array := board.BiscuitMics()
	d := NewDataClient("follow-up-beam-test", mic, nil, aec.New(array.NumMics()))
	scorer := &followUpScorer{}
	d.newSpeechStream = func() speechScorer { return scorer }
	d.conn = conn

	channel := func() int {
		d.pipeMu.Lock()
		defer d.pipeMu.Unlock()
		return d.beam.OutputChannel(-1)
	}
	wait := func(message string, condition func() bool) {
		t.Helper()
		deadline := time.Now().Add(time.Second)
		for !condition() {
			if time.Now().After(deadline) {
				t.Fatal(message)
			}
			time.Sleep(time.Millisecond)
		}
	}

	d.StartFollowUp(5)
	defer d.StopMic()
	wait("follow-up did not start scoring audio", func() bool { return scorer.frames.Load() > 0 })
	if got := channel(); got != array.Centre {
		t.Fatalf("follow-up started on channel %d, want centre channel %d", got, array.Centre)
	}
	d.RequestBeamLock() // A late request from the prior turn can arrive here.
	first := scorer.frames.Load()
	wait("follow-up did not process the early lock request", func() bool { return scorer.frames.Load() >= first+2 })
	if got := channel(); got != array.Centre {
		t.Fatalf("early request selected channel %d before speech", got)
	}
	if audio, _ := sink.counts(); audio != 0 {
		t.Fatalf("sent %d audio frames before speech", audio)
	}

	scorer.speech.Store(true)
	wait("follow-up did not send audio when speech started", func() bool {
		audio, _ := sink.counts()
		return audio > 0
	})
	d.RequestBeamLock() // Emulate the controller accepting the speech.
	wait("follow-up did not select a perimeter mic after speech", func() bool { return channel() != array.Centre })
}

func TestFollowUpSpeechGate(t *testing.T) {
	gate := turnSpeechGate{followUp: true}
	inputs := []struct {
		prob    float32
		audible bool
		want    bool
	}{
		{0.39, true, false},
		{0.07, true, false},
		{0.39, true, false},
		{0.39, false, false},
		{0.39, true, false},
		{0.37, true, true},
		{0.51, false, true},
		{0.39, true, false},
	}
	for i, in := range inputs {
		if got := gate.isSpeech(in.prob, in.audible); got != in.want {
			t.Fatalf("period %d speech=%v, want %v", i, got, in.want)
		}
	}

	initial := turnSpeechGate{}
	for range 3 {
		if initial.isSpeech(0.39, true) {
			t.Fatal("initial turns must use the usual Silero threshold")
		}
	}
}
