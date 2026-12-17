// Listing 8.1 -- Go edge rate limiter and session router.
//
// Teaching pattern from Chapter 8: per-identity token buckets and sticky
// session routing at the edge gateway, before expensive model calls begin.
// The Python twin in edge.py implements identical semantics and carries
// the test suite; production deployments replace the in-process bucket
// map with distributed counters (Redis) and add identity checks,
// observability, and failure handling.
package edge

import (
	"crypto/sha256"
	"encoding/binary"
	"sync"
	"time"
)

// TokenBucket is a concurrency-safe per-key token bucket.
type TokenBucket struct {
	mu           sync.Mutex
	capacity     float64
	refillPerSec float64
	buckets      map[string]*bucketState
	now          func() time.Time
}

type bucketState struct {
	tokens  float64
	updated time.Time
}

// NewTokenBucket builds a limiter holding up to capacity tokens per key,
// refilling at refillPerSec tokens per second.
func NewTokenBucket(capacity, refillPerSec float64) *TokenBucket {
	return &TokenBucket{
		capacity:     capacity,
		refillPerSec: refillPerSec,
		buckets:      make(map[string]*bucketState),
		now:          time.Now,
	}
}

// Allow consumes one token for key. It reports whether the request may
// proceed, the tokens remaining, and how long to wait before retrying.
func (t *TokenBucket) Allow(key string) (allowed bool, remaining float64, retryAfter time.Duration) {
	t.mu.Lock()
	defer t.mu.Unlock()
	now := t.now()
	state, ok := t.buckets[key]
	if !ok {
		state = &bucketState{tokens: t.capacity, updated: now}
		t.buckets[key] = state
	}
	elapsed := now.Sub(state.updated).Seconds()
	if elapsed > 0 {
		state.tokens += elapsed * t.refillPerSec
		if state.tokens > t.capacity {
			state.tokens = t.capacity
		}
		state.updated = now
	}
	if state.tokens >= 1 {
		state.tokens--
		return true, state.tokens, 0
	}
	deficit := 1 - state.tokens
	if t.refillPerSec > 0 {
		retryAfter = time.Duration(deficit / t.refillPerSec * float64(time.Second))
	}
	return false, state.tokens, retryAfter
}

// Backend is one inference node in the routing pool.
type Backend struct {
	Name    string
	URL     string
	Healthy bool
	Weight  int
}

// SessionRouter keeps one session on one healthy backend so cached prompt
// prefixes and conversation state stay warm.
type SessionRouter struct {
	mu       sync.Mutex
	backends []*Backend
	affinity map[string]*Backend
}

// NewSessionRouter builds a router over the given pool.
func NewSessionRouter(backends []*Backend) *SessionRouter {
	return &SessionRouter{backends: backends, affinity: make(map[string]*Backend)}
}

// Route returns the session's backend, reassigning when the current one
// turns unhealthy. It returns nil when no backend is healthy.
func (r *SessionRouter) Route(sessionID string) *Backend {
	r.mu.Lock()
	defer r.mu.Unlock()
	if current, ok := r.affinity[sessionID]; ok && current.Healthy {
		return current
	}
	total := 0
	for _, b := range r.backends {
		if b.Healthy {
			total += b.Weight
		}
	}
	if total == 0 {
		delete(r.affinity, sessionID)
		return nil
	}
	sum := sha256.Sum256([]byte(sessionID))
	slot := int(binary.BigEndian.Uint64(sum[:8]) % uint64(total))
	for _, b := range r.backends {
		if !b.Healthy {
			continue
		}
		if slot < b.Weight {
			r.affinity[sessionID] = b
			return b
		}
		slot -= b.Weight
	}
	return nil
}

// SetHealth flips a backend's health flag; its sessions move on next Route.
func (r *SessionRouter) SetHealth(name string, healthy bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, b := range r.backends {
		if b.Name == name {
			b.Healthy = healthy
		}
	}
}
