package main

import (
	"context"
	"math"
	"os"
	"strconv"

	"github.com/tmc/langchaingo/llms"
)

// temperatureLLM sends a fixed sampling temperature with every request that
// does not set one itself. Without it, langchaingo's OpenAI client sends
// temperature 0, which models such as gpt-6-luna reject with HTTP 400
// ("Only the default (1) value is supported").
type temperatureLLM struct {
	llms.Model
	temperature float64
}

func (t temperatureLLM) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	// Caller options come last so an explicit temperature still wins.
	opts := append([]llms.CallOption{llms.WithTemperature(t.temperature)}, options...)
	return t.Model.GenerateContent(ctx, messages, opts...)
}

func (t temperatureLLM) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	return llms.GenerateFromSinglePrompt(ctx, t, prompt, options...)
}

// openAITemperature returns LLM_TEMPERATURE for the OpenAI provider, or nil
// when it is unset or invalid.
func openAITemperature() *float64 {
	value := os.Getenv("LLM_TEMPERATURE")
	if value == "" {
		return nil
	}
	parsed, err := strconv.ParseFloat(value, 64)
	if err != nil || parsed < 0 || math.IsNaN(parsed) || math.IsInf(parsed, 0) {
		log.Warnf("Invalid LLM_TEMPERATURE value %q, ignoring (must be a non-negative finite number)", value)
		return nil
	}
	return &parsed
}
