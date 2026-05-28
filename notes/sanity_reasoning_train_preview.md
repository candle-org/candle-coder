# Counts
- math: 1999
- general: 949
- coding: 847

# Examples
{
  "category": "math",
  "id": "opus_trace_reasoning_sample-003758",
  "metadata": {
    "model": null,
    "difficulty": "medium",
    "category": "simple logic and math",
    "language": null,
    "domain": null,
    "has_inverted_reasoning": false,
    "has_reasoning_bubble": false,
    "context_chars": 659,
    "source_index": 3758
  },
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful AI assistant.",
      "has_tool_calls": false
    },
    {
      "role": "user",
      "content": "A dietitian ate three-fourths of her lunch during her lunch break. If the total amount of food she had prepared for lunch had 40 calories, and the recommended calorie intake by the",
      "has_tool_calls": false
    },
    {
      "role": "assistant",
      "content": "She ate 3/4 × 40 = 30 calories. 30 − 25 = 5 more calories than the recommended amount.",
      "has_tool_calls": false
    }
  ]
}
{
  "category": "coding",
  "id": "opus_trace_reasoning_sample-002014",
  "metadata": {
    "language": "python",
    "domain": null,
    "model": "claude-opus-4-6",
    "has_inverted_reasoning": false,
    "has_reasoning_bubble": false,
    "context_chars": 2743,
    "source_index": 2014
  },
  "messages": [
    {
      "role": "system",
      "content": "You are a computer science tutor. Explain concepts clearly with examples.",
      "has_tool_calls": false
    },
    {
      "role": "user",
      "content": "What is the time complexity of building a heap from an unsorted array? Explain why it's O(n), not O(n log n).",
      "has_tool_calls": false
    },
    {
      "role": "assistant",
      "content": "<think> The user is asking about the time complexity of building a heap, specifically why Floyd's algorithm is O(n) rather than the naive O(n log n). This is one of the most counte",
      "has_tool_calls": false
    }
  ]
}
{
  "category": "general",
  "id": "f246b693071a7ca4f0fbf9aa072bcf0b",
  "metadata": {
    "input_tokens": 63,
    "inverted_reasoning": 206,
    "output_tokens": 6,
    "teacher_model": "claude-opus-4-7-max",
    "inversion_model": "Jackrong/Trace-Inverter-4B",
    "language": null,
    "domain": "general",
    "model": null,
    "has_inverted_reasoning": true,
    "has_reasoning_bubble": true,
    "context_chars": 4146,
    "source_index": 1526
  },
  "messages": [
    {
      "role": "user",
      "content": "Context: Taylor opened the door for their friend Ash and they walked in.  Question: What does Taylor need to do before this?  Which one of these answers best answers the question a",
      "has_tool_calls": false
    },
    {
      "role": "assistant",
      "content": "<think> 1.  **Identify the core action in the context:** The context describes Taylor opening the door for Ash and they walking in. The specific action of interest is \"opening the ",
      "has_tool_calls": false
    }
  ]
}

