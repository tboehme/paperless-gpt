package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"text/template"

	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// gpt-6 models reject temperature 0 (issue #1282). With LLM_TEMPERATURE set,
// the OpenAI provider must send that value on metadata requests; without it,
// the request keeps langchaingo's default.
func TestOpenAIMetadataTemperature(t *testing.T) {
	tests := []struct {
		name            string
		env             string
		wantTemperature any
	}{
		{name: "set to 1", env: "1", wantTemperature: 1.0},
		{name: "set to 0.3", env: "0.3", wantTemperature: 0.3},
		{name: "unset", env: "", wantTemperature: 0.0},
		{name: "invalid", env: "-1", wantTemperature: 0.0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var body map[string]any
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				raw, err := io.ReadAll(r.Body)
				require.NoError(t, err)
				require.NoError(t, json.Unmarshal(raw, &body))
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `{"id":"c1","object":"chat.completion","created":1,"model":"gpt-6-luna",`+
					`"choices":[{"index":0,"message":{"role":"assistant","content":"Invoice 42"},"finish_reason":"stop"}],`+
					`"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
			}))
			defer srv.Close()

			t.Setenv("LLM_TEMPERATURE", tt.env)
			t.Setenv("OPENAI_BASE_URL", srv.URL)
			previousProvider, previousModel, previousKey := llmProvider, llmModel, openaiAPIKey
			llmProvider, llmModel, openaiAPIKey = "openai", "gpt-6-luna", "test-key"
			t.Cleanup(func() { llmProvider, llmModel, openaiAPIKey = previousProvider, previousModel, previousKey })

			llm, err := createLLM()
			require.NoError(t, err)
			app := &App{LLM: llm}

			tmpl := template.Must(template.New("title").Parse("{{.Content}}"))
			title, err := app.getSuggestedTitle(context.Background(), "Invoice 42 content", "scan.pdf", logrus.WithField("test", t.Name()), tmpl)
			require.NoError(t, err)
			assert.Equal(t, "Invoice 42", title)
			assert.Equal(t, tt.wantTemperature, body["temperature"], "request body: %v", body)
		})
	}
}
