"""Example: Coding agent for code generation and debugging."""

import asyncio

from flashagent import CodingAgent
from flashagent.llm import OpenAILLM


async def main():
    # Initialize with a code-optimized LLM
    llm = OpenAILLM(model="gpt-4o", temperature=0.2)

    # Create coding agent
    agent = CodingAgent(llm=llm, verbose=True)

    # Example 1: Generate code from specification
    print("=" * 50)
    print("Code Generation")
    print("=" * 50)

    code = await agent.generate_code(
        "Create a Python class for a binary search tree with insert, search, "
        "and in-order traversal methods. Include type hints and docstrings.",
        language="python",
    )
    print(f"Generated code:\n{code}")

    # Example 2: Debug code
    print("\n" + "=" * 50)
    print("Code Debugging")
    print("=" * 50)

    buggy_code = """
def fibonacci(n):
    if n <= 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n-1) + fibonacci(n-3)  # Bug: should be n-2
"""
    fix = await agent.debug(
        buggy_code,
        error="fibonacci(5) returns 3 instead of expected 5",
        language="python",
    )
    print(f"Fix:\n{fix}")

    # Example 3: Code review
    print("\n" + "=" * 50)
    print("Code Review")
    print("=" * 50)

    review_code = """
import os
import subprocess

def run_command(cmd):
    result = subprocess.run(cmd, shell=True, capture_output=True)
    return result.stdout.decode()

def read_file(path):
    f = open(path)
    data = f.read()
    return data
"""
    review = await agent.review_code(review_code, language="python")
    print(f"Review:\n{review}")


if __name__ == "__main__":
    asyncio.run(main())
