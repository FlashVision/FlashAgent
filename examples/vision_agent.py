"""Example: Vision agent for image analysis and OCR."""

import asyncio

from flashagent import VisionAgent
from flashagent.llm import OpenAILLM


async def main():
    # Initialize with a multimodal LLM
    llm = OpenAILLM(model="gpt-4o", temperature=0.3)

    # Create vision agent
    agent = VisionAgent(llm=llm, verbose=True)

    # Example 1: Describe an image
    print("=" * 50)
    print("Image Description")
    print("=" * 50)

    description = await agent.describe_image("./assets/sample_image.png")
    print(f"Description: {description}")

    # Example 2: OCR - Extract text from image
    print("\n" + "=" * 50)
    print("Text Extraction (OCR)")
    print("=" * 50)

    text = await agent.extract_text("./assets/document.png")
    print(f"Extracted text: {text}")

    # Example 3: Visual QA
    print("\n" + "=" * 50)
    print("Visual Question Answering")
    print("=" * 50)

    answer = await agent.visual_qa(
        "./assets/chart.png",
        "What trend does this chart show? What are the peak values?"
    )
    print(f"Answer: {answer}")

    # Example 4: Document analysis
    print("\n" + "=" * 50)
    print("Document Analysis")
    print("=" * 50)

    analysis = await agent.analyze_document("./assets/invoice.png")
    print(f"Analysis: {analysis}")


if __name__ == "__main__":
    asyncio.run(main())
