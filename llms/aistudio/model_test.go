package aistudio

import (
	"net/http"
	"strings"
	"sync"
	"testing"

	llmberjack "github.com/checkmarble/llmberjack"
	"github.com/h2non/gock"
	"github.com/stretchr/testify/assert"
	"google.golang.org/genai"
)

func ptr(s string) *string { return &s }

// The configured model must be resolved as request > provider > adapter, and
// an empty model name counts as "not configured" at every level.
func TestModelResolution(t *testing.T) {
	tests := []struct {
		name     string
		request  *string
		provider *string
		adapter  *string
		want     string // model expected in the HTTP call; empty means an error is expected.
	}{
		{name: "nothing configured"},
		{name: "empty request model only", request: ptr("")},
		{name: "empty everywhere", request: ptr(""), provider: ptr(""), adapter: ptr("")},
		{name: "adapter default", adapter: ptr("default"), want: "default"},
		{name: "provider overrides adapter", provider: ptr("provider"), adapter: ptr("default"), want: "provider"},
		{name: "request overrides provider", request: ptr("request"), provider: ptr("provider"), adapter: ptr("default"), want: "request"},
		{name: "empty request falls back to provider", request: ptr(""), provider: ptr("provider"), adapter: ptr("default"), want: "provider"},
		{name: "empty request falls back to adapter", request: ptr(""), adapter: ptr("default"), want: "default"},
		{name: "empty provider falls back to adapter", provider: ptr(""), adapter: ptr("default"), want: "default"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			defer gock.Off()

			httpClient := &http.Client{}
			gock.InterceptClient(httpClient)

			var mu sync.Mutex
			var seen []string

			gock.New("https://location-aiplatform.googleapis.com").
				Post("/.*").
				Persist().
				AddMatcher(func(req *http.Request, _ *gock.Request) (bool, error) {
					mu.Lock()
					seen = append(seen, modelFromPath(req.URL.Path))
					mu.Unlock()
					return true, nil
				}).
				Reply(http.StatusOK).
				SetHeader("content-type", "application/json").
				BodyString(`{"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},"finishReason":"STOP"}]}`)

			opts := []Opt{WithBackend(genai.BackendVertexAI), WithLocation("location"), WithProject("project")}
			if tt.provider != nil {
				opts = append(opts, WithDefaultModel(*tt.provider))
			}
			provider, err := New(opts...)
			assert.NoError(t, err)

			var llm *llmberjack.Llmberjack
			if tt.adapter != nil {
				llm, err = llmberjack.New(llmberjack.WithDefaultProvider(provider), llmberjack.WithHttpClient(httpClient), llmberjack.WithDefaultModel(*tt.adapter))
			} else {
				llm, err = llmberjack.New(llmberjack.WithDefaultProvider(provider), llmberjack.WithHttpClient(httpClient))
			}
			assert.NoError(t, err)

			req := llmberjack.NewUntypedRequest().WithText(llmberjack.RoleUser, "user text")
			if tt.request != nil {
				req = req.WithModel(*tt.request)
			}

			_, err = req.Do(t.Context(), llm)

			mu.Lock()
			defer mu.Unlock()

			if tt.want == "" {
				assert.ErrorContains(t, err, "no model was configured")
				assert.Empty(t, seen, "no HTTP request must be attempted")
				return
			}

			assert.NoError(t, err)
			assert.Equal(t, []string{tt.want}, seen)
		})
	}
}

// modelFromPath extracts the model from ".../models/<model>:generateContent".
func modelFromPath(path string) string {
	_, rest, _ := strings.Cut(path, "/models/")
	model, _, _ := strings.Cut(rest, ":")
	return model
}
