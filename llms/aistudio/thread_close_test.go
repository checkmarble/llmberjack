package aistudio

import (
	"net/http"
	"reflect"
	"testing"

	llmberjack "github.com/checkmarble/llmberjack"
	"github.com/h2non/gock"
	"github.com/stretchr/testify/assert"
	"google.golang.org/genai"
)

// openThreads counts the threads a history still holds.
func openThreads(h *llmberjack.History[*genai.Content]) int {
	return reflect.ValueOf(h).Elem().FieldByName("history").Len()
}

func TestFailedCallClosesCreatedThread(t *testing.T) {
	defer gock.Off()

	httpClient := &http.Client{}
	provider, _ := New(WithBackend(genai.BackendVertexAI), WithLocation("location"), WithProject("project"))
	llm, _ := llmberjack.New(llmberjack.WithDefaultProvider(provider), llmberjack.WithDefaultModel("themodel"), llmberjack.WithHttpClient(httpClient))

	gock.InterceptClient(httpClient)

	gock.New("https://location-aiplatform.googleapis.com").
		Post("/v1beta1/projects/project/locations/location/publishers/google/models/themodel:generateContent").
		Reply(http.StatusTooManyRequests).
		SetHeader("content-type", "application/json").
		BodyString(`{"error": {"code": 429, "message": "Resource exhausted.", "status": "RESOURCE_EXHAUSTED"}}`)

	resp, err := llmberjack.NewUntypedRequest().
		CreateThread().
		WithInstruction("system text").
		WithText(llmberjack.RoleUser, "user text").
		Do(t.Context(), llm)

	assert.Nil(t, resp)
	assert.ErrorContains(t, err, "429")
	assert.True(t, gock.IsDone())
	assert.Zero(t, openThreads(&provider.history))
}
