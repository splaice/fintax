---
title: Fintax Multi-Syntax Showcase
author: fintax
version: 0.2.0
tags:
  - language-detection
  - syntax-highlighting
  - pager
---

# Fintax Multi-Syntax Showcase

This document demonstrates **`fintax`** detecting and segmenting all **25 supported syntaxes** inside a single Markdown file, rendered by `fintax --less` with left-side line numbers and horizontal syntax dividers.

> Every horizontal rule shows the **line range** on the left and the **detected language** on the right, without occupying a source line number.

## 1. Rust (untagged fence — detected purely by content)

```
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct TokenCount {
    pub total: usize,
    pub buckets: HashMap<String, u64>,
}

pub fn count_words(input: &str) -> Result<TokenCount, String> {
    let mut buckets: HashMap<String, u64> = HashMap::new();
    let mut total = 0usize;
    for word in input.split_whitespace() {
        *buckets.entry(word.to_lowercase()).or_insert(0) += 1;
        total += 1;
    }
    Ok(TokenCount { total, buckets })
}
```

## 2. Python (untagged fence — detected purely by content)

```
from dataclasses import dataclass
from typing import Dict, Iterable

@dataclass
class Summary:
    total: int
    counts: Dict[str, int]

def summarize(items: Iterable[str]) -> Summary:
    counts: Dict[str, int] = {}
    for item in items:
        key = item.strip().lower()
        if key:
            counts[key] = counts.get(key, 0) + 1
    return Summary(total=sum(counts.values()), counts=counts)
```

## 3. JavaScript

```javascript
export async function fetchMetrics(endpoint, { timeoutMs = 5000 } = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(endpoint, { signal: controller.signal });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}: ${response.statusText}`);
    }
    return await response.json();
  } finally {
    clearTimeout(timer);
  }
}
```

## 4. Go

```go
package metrics

import (
	"context"
	"fmt"
	"time"
)

type Sample struct {
	Name      string
	Latency   time.Duration
	Succeeded bool
}

func Record(ctx context.Context, ch chan<- Sample, s Sample) error {
	select {
	case ch <- s:
		return nil
	case <-ctx.Done():
		return fmt.Errorf("record %s: %w", s.Name, ctx.Err())
	}
}
```

## 5. C

```c
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>

typedef struct {
    uint32_t hash;
    size_t length;
} Digest;

static Digest fnv1a_32(const uint8_t *data, size_t len) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint32_t)data[i];
        h *= 16777619u;
    }
    return (Digest){ .hash = h, .length = len };
}
```

## 6. Java

```java
package dev.fintax.demo;

import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

public final class LanguageReport {
    public Map<String, Long> tally(List<String> languages) {
        return languages.stream()
            .filter(name -> name != null && !name.isBlank())
            .collect(Collectors.groupingBy(String::toLowerCase, Collectors.counting()));
    }
}
```

## 7. C#

```csharp
using System;
using System.Collections.Generic;
using System.Linq;

namespace Fintax.Demo
{
    public sealed record SegmentSummary(string Language, int StartLine, int EndLine);

    public static class ReportBuilder
    {
        public static IReadOnlyList<string> TopLanguages(IEnumerable<SegmentSummary> segments) =>
            segments
                .GroupBy(s => s.Language, StringComparer.OrdinalIgnoreCase)
                .OrderByDescending(g => g.Count())
                .Select(g => $"{g.Key}: {g.Count()}")
                .ToList();
    }
}
```

## 8. Swift

```swift
import Foundation

struct SyntaxSpan: Hashable, Codable {
    let language: String
    let startLine: Int
    let endLine: Int

    var lineCount: Int {
        max(0, endLine - startLine + 1)
    }
}

func describe(spans: [SyntaxSpan]) -> [String] {
    spans.map { span in
        "\(span.language) [\(span.startLine)-\(span.endLine)] (\(span.lineCount) lines)"
    }
}
```

## 9. Kotlin

```kotlin
package dev.fintax.demo

data class HighlightSpan(
    val language: String,
    val startLine: Int,
    val endLine: Int,
)

fun groupByLanguage(spans: List<HighlightSpan>): Map<String, Int> =
    spans.groupingBy { it.language.lowercase() }.fold(0) { acc, span ->
        acc + (span.endLine - span.startLine + 1)
    }
```

## 10. Ruby

```ruby
module FintaxDemo
  class SegmentFormatter
    def initialize(segments)
      @segments = segments
    end

    def render_summary
      @segments.map do |seg|
        range = "#{seg[:start_line]}-#{seg[:end_line]}"
        format("%-10s %s (%.2f)", range, seg[:language], seg[:confidence])
      end.join("\n")
    end
  end
end
```

## 11. PHP

```php
<?php

declare(strict_types=1);

namespace Fintax\Demo;

final class SegmentRegistry
{
    /** @var array<string, int> */
    private array $counts = [];

    public function record(string $language, int $lines): void
    {
        $key = strtolower(trim($language));
        $this->counts[$key] = ($this->counts[$key] ?? 0) + max(0, $lines);
    }

    public function total(string $language): int
    {
        return $this->counts[strtolower($language)] ?? 0;
    }
}
```

## 12. Lua

```lua
local M = {}

function M.summarize_segments(segments)
  local totals = {}
  for _, seg in ipairs(segments) do
    local lang = seg.language or "plain"
    local span = (seg.end_line - seg.start_line) + 1
    totals[lang] = (totals[lang] or 0) + span
  end
  return totals
end

return M
```

## 13. SQL

```sql
WITH ranked_segments AS (
    SELECT
        document_id,
        language_name,
        (end_line - start_line + 1) AS line_count,
        ROW_NUMBER() OVER (PARTITION BY document_id ORDER BY confidence DESC) AS rank_num
    FROM detected_segments
    WHERE confidence >= 0.85
)
SELECT language_name, COUNT(*) AS segment_total, SUM(line_count) AS total_lines
FROM ranked_segments
WHERE rank_num <= 5
GROUP BY language_name
ORDER BY total_lines DESC;
```

## 14. YAML

```yaml
pipeline:
  name: fintax-release
  triggers:
    - push
    - pull_request
  jobs:
    verify:
      runs-on: ubuntu-latest
      steps:
        - name: Check and test
          run: just test
```

## 15. TOML

```toml
[package]
name = "fintax-showcase"
version = "0.2.0"
edition = "2024"

[settings]
line_numbers = true
max_width = 100
languages = ["rust", "python", "sql", "toml"]
```

## 16. Shell

```sh
#!/usr/bin/env bash
set -euo pipefail

target="${1:-examples/showcase.md}"
if [[ ! -f "$target" ]]; then
  printf 'error: %s not found\n' "$target" >&2
  exit 1
fi

for flag in --segments --json; do
  ./target/blood/fintax "$flag" "$target" | head -n 5
done
```

## 17. JSON

```json
{
  "name": "fintax",
  "model": "FTX3",
  "classes": 25,
  "features": {
    "buckets": 65536,
    "quantization": "int8",
    "window_pooling": true
  },
  "formats": ["rust", "python", "json", "markdown"]
}
```

## 18. HTML

```html
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <title>Fintax Pager Preview</title>
  </head>
  <body>
    <main class="container">
      <h1>Multi-Syntax Document</h1>
      <p>Detected sections render with GrokNight colors.</p>
    </main>
  </body>
</html>
```

## 19. CSS

```css
:root {
  --bg-canvas: #161618;
  --fg-primary: #e8e6e2;
  --accent-pink: #e278a6;
}

.syntax-divider {
  display: flex;
  justify-content: space-between;
  color: var(--accent-pink);
  border-bottom: 1px solid #3a383c;
  padding: 0.25rem 0.5rem;
}
```

## 20. INI

```ini
[pager]
theme = grok-night
line_numbers = yes
tab_width = 4
default_wrap = auto

[paths]
cache_dir = /var/cache/fintax
config_file = /etc/fintax/mess.conf
```

## 21. Makefile

```makefile
CC := clang
CFLAGS := -O2 -Wall -Wextra -std=c11
TARGET := build/demo

.PHONY: all clean test

all: $(TARGET)

$(TARGET): src/main.c
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -rf build
```

## 22. Dockerfile

```dockerfile
FROM alpine:3.20 AS runtime
LABEL org.opencontainers.image.title="fintax-mess"
WORKDIR /app
RUN apk add --no-cache ca-certificates
COPY target/blood/fintax /usr/local/bin/fintax
COPY examples/showcase.md /app/showcase.md
ENV TERM=xterm-256color
ENTRYPOINT ["/usr/local/bin/fintax", "--less", "/app/showcase.md"]
```

## 23. Diff

```diff
--- a/src/ui.rs
+++ b/src/ui.rs
@@ -42,7 +42,8 @@ fn draw_header(app: &App) {
-    let title = "markdown";
+    let title = format!("fintax · {}", app.detected_language());
+    let segments = app.segment_count();
     render_title(title);
 }
```

## 24. Markdown

```markdown
### Nested Markdown Sample

- **Bold emphasis** and *italic prose*
- Inline `fintax.analyze_with_hints` call
- [Project documentation](https://example.org/fintax)
- [x] Verify all 25 language classes
```

## 25. Plain Text

```text
The morning train crossed the iron bridge just as fog lifted off the river.
Passengers folded their newspapers, gathered their coats, and watched the
station platform slide slowly into view beneath the pale winter sunlight.
```
