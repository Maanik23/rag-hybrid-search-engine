# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |

## Reporting a Vulnerability

If you discover a security vulnerability, please report it responsibly:

1. **Do not** open a public GitHub issue
2. Email [maanik.p.garg@gmail.com](mailto:maanik.p.garg@gmail.com) with details
3. Allow 48 hours for an initial response

## Security Considerations

- **API Keys**: Never commit API keys. Use `.env` files or environment variables
- **Database**: Deploy PostgreSQL with authentication and TLS in production
- **SQL Injection**: All queries use parameterized statements via SQLAlchemy/LangChain
- **Input Validation**: API inputs are validated via Pydantic models with field constraints
- **Dependencies**: Regularly update dependencies to patch known vulnerabilities
