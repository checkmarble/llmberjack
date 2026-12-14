package openai

import (
	"net/http"
	"reflect"
	"sync/atomic"
	"testing"

	llmberjack "github.com/checkmarble/llmberjack"
	"github.com/h2non/gock"
	"github.com/openai/openai-go"
	"github.com/stretchr/testify/assert"
)

// openThreads counts the threads a history still holds.
func openThreads(h *llmberjack.History[openai.ChatCompletionMessageParamUnion]) int {
	return reflect.ValueOf(h).Elem().FieldByName("history").Len()
}

func TestFailedCallClosesCreatedThread(t *testing.T) {
	defer gock.Off()

	provider, _ := New(WithApiKey("apikey"))
	llm, _ := llmberjack.New(llmberjack.WithDefaultProvider(provider), llmberjack.WithDefaultModel("themodel"))

	var calls atomic.Int32

	// The SDK retries a 429 on its own: answer every attempt, without delay.
	gock.New("https://api.openai.com").
		Post("/v1/chat/completions").
		Persist().
		AddMatcher(func(*http.Request, *gock.Request) (bool, error) {
			calls.Add(1)
			return true, nil
		}).
		Reply(http.StatusTooManyRequests).
		SetHeader("content-type", "application/json").
		SetHeader("retry-after-ms", "1").
		BodyString(`{"error": {"message": "Rate limit reached", "type": "requests", "code": "rate_limit_exceeded"}}`)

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
