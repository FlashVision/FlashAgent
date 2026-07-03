# Security Policy

## Supported Versions

| Version | Supported          |
|---------|--------------------|
| 1.0.x   | :white_check_mark: |

## Reporting a Vulnerability

If you discover a security vulnerability in FlashAgent, please report it responsibly.

### How to Report

1. **Do NOT** create a public GitHub issue for security vulnerabilities
2. Email: flashvision.ai@gmail.com
3. Include:
   - Description of the vulnerability
   - Steps to reproduce
   - Potential impact
   - Suggested fix (if any)

### Response Timeline

- **Acknowledgment**: Within 48 hours
- **Assessment**: Within 1 week
- **Fix**: Depends on severity (critical: 72h, high: 1 week, medium: 2 weeks)

## Security Considerations

### Code Execution

The `CodeExecutorTool` executes code in subprocesses. In production:
- Run agents in isolated containers
- Set strict timeouts
- Limit filesystem access
- Use the `sandbox=True` option

### API Keys

- Never commit API keys to version control
- Use environment variables or secret management systems
- Rotate keys regularly

### LLM Prompt Injection

- Validate and sanitize user inputs before passing to agents
- Use system prompts to constrain agent behavior
- Implement output filtering for sensitive information

### Memory Systems

- Long-term memory may persist sensitive information
- Implement data retention policies
- Encrypt persistent storage in production
