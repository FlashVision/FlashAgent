# Tools

Tools give agents the ability to interact with the external world.

## Built-in Tools

### CalculatorTool

Safe mathematical expression evaluation.

```python
from flashagent.tools import CalculatorTool

calc = CalculatorTool()
result = await calc.execute(expression="sqrt(144) + 3^2")  # "21"
```

Supports: arithmetic, trig, log, sqrt, factorial, pi, e.

### WebSearchTool

Search the web using DuckDuckGo.

```python
from flashagent.tools import WebSearchTool

search = WebSearchTool(max_results=5)
result = await search.execute(query="latest AI research papers 2026")
```

Requires: `pip install flashagent[search]`

### CodeExecutorTool

Execute code in a sandboxed environment.

```python
from flashagent.tools import CodeExecutorTool

executor = CodeExecutorTool(timeout=30, allowed_languages=["python", "bash"])
result = await executor.execute(code="print(sum(range(100)))", language="python")
```

### FileReadTool / FileWriteTool

Read and write files.

```python
from flashagent.tools import FileReadTool, FileWriteTool

reader = FileReadTool(base_dir="/workspace")
writer = FileWriteTool(base_dir="/workspace")
```

### VisionTool

Image analysis, OCR, and visual QA.

```python
from flashagent.tools import VisionTool

vision = VisionTool(llm=multimodal_llm)
description = await vision.execute(image_path="photo.jpg", task="describe")
text = await vision.execute(image_path="doc.png", task="ocr")
```

## Creating Custom Tools

### Method 1: Function-based

```python
from flashagent import Tool

def get_weather(city: str) -> str:
    return f"Weather in {city}: Sunny, 25°C"

weather_tool = Tool(
    name="weather",
    description="Get current weather for a city",
    func=get_weather,
    parameters={"city": {"type": "string", "description": "City name", "required": True}},
)
```

### Method 2: Class-based

```python
from flashagent.tools.base import BaseTool

class WeatherTool(BaseTool):
    name = "weather"
    description = "Get current weather"
    parameters = {"city": {"type": "string", "required": True}}

    async def execute(self, city: str, **kwargs) -> str:
        # Your implementation
        return f"Weather in {city}: Sunny, 25°C"
```

## Tool Schema

Tools automatically generate JSON schemas for LLM function calling:

```python
tool.to_schema()
# {
#   "name": "calculator",
#   "description": "...",
#   "parameters": {"type": "object", "properties": {...}, "required": [...]}
# }
```
