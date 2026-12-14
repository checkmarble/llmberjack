package anthropic

import (
	"net/http"
	"reflect"
	"sync/atomic"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	llmberjack "github.com/checkmarble/llmberjack"
	"github.com/h2non/gock"
	"github.com/stretchr/testify/assert"
)

// openThreads counts the threads a history still holds.
func openThreads(h *llmberjack.History[anthropic.MessageParam]) int {
	return reflect.ValueOf(h).Elem().FieldByName("history").Len()
}

func TestFailedCallClosesCreatedThread(t *testing.T) {
	defer gock.Off()

	httpClient := &http.Client{}
	provider, _ := New(WithBackend(BackendAnthropic), WithApiKey("key"), WithBaseUrl("https://api.anthropic.test/"))
	llm, _ := llmberjack.New(llmberjack.WithDefaultProvider(provider), llmberjack.WithDefaultModel("claude-opus-4-6"), llmberjack.WithHttpClient(httpClient))

	gock.InterceptClient(httpClient)

	var calls atomic.Int32

	// The SDK retries a 429 on its own: answer every attempt, without delay.
	gock.New("https://api.anthropic.test").
		Post("/v1/messages").
		Persist().
		AddMatcher(func(*http.Request, *gock.Request) (bool, error) {
			calls.Add(1)
			return true, nil
		}).
		Reply(http.StatusTooManyRequests).
		SetHeader("content-type", "application/json").
		SetHeader("retry-after-ms", "1").
		BodyString(`{"type": "error", "error": {"type": "rate_limit_error", "message": "Rate limited"}}`)

	resp, err := llmberjack.NewUntypedRequest().
		CreateThread().
		WithInstruction("system text").
		WithText(llmberjack.RoleUser, "user text").
		Do(t.Context(), llm)

	assert.Nil(t, resp)
	assert.ErrorContains(t, err, "429")
	assert.NotZero(t, calls.Load())
	assert.Zero(t, openThreads(&provider.history))
}
