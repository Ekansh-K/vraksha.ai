# Vriksha assistant pilot

The assistant uses its own HTTPS endpoint and CloudFormation stack. Photo checks use their existing endpoint. Tester allowances cover 120 transcription, 240 reply, and 100 speech reservations per tester slot. These cumulative limits do not reset daily. Reissuing a code for the same tester keeps that slot's usage. The presentation allowance increases the previous limits without deleting counters. Provider credits and code expiry remain separate checks.

## Prepare the pilot

1. In a dedicated Sarvam workspace, have the owner select **No retention** for Model APIs and turn off model training for the organisation. Review the account's current prices and available credits. Store the workspace key in an AWS Secrets Manager secret with the JSON field `api_key`. Developer-side checks that need the key should pass its dynamic reference through `asm-exec`.
2. Have an AWS administrator deploy `infra/aws/assistant-artifacts.yaml` in the assistant's Region to create the private code bucket. After the first assistant deployment, update the artifacts stack with the `AssistantRuntimeRoleArn` output and the physical ID of the assistant stack's `Api` resource. Configure the developer's CLI to assume the resulting `ReleaseRoleArn`. An administrator handles initial deployment and updates that require resolving the Sarvam secret.
3. Generate up to five independent 32-byte hex codes with a cryptographically secure generator. Share each code privately with its tester. Pass only the SHA-256 hex digests and expiry times to CloudFormation as `TesterCodes`. Use tester IDs `tester-1` through `tester-5`. Expiry is an integer Unix timestamp. Preserve the tester ID if you replace a code.

```json
{
  "<sha256-of-the-64-character-hex-code>": {"id": "tester-1", "expires": 1796601600}
}
```

## Deploy and verify

Package only `handler.py` at the root of a ZIP. Upload it under an immutable `assistant/` object key in the artifact bucket. Deploy `infra/aws/assistant-pilot.yaml` with that bucket and key. The stack can start paused before the Sarvam key is available. After checking the workspace policy, set the Sarvam secret ARN, the tester digest JSON, and `AssistantEnabled=true`. Changing it back to `false` pauses online requests while preserving tester counters. Increment `SecretRevision` when rotating the provider key so the Lambda configuration refreshes the reference.

```powershell
python -m unittest discover -s infra/aws/assistant -v
uvx cfn-lint infra/aws/assistant-pilot.yaml
Compress-Archive -LiteralPath infra/aws/assistant/handler.py -DestinationPath scratch/assistant-handler.zip -Force
```

Use the `AssistantEndpoint` stack output for the Android tester build. Check that an unauthenticated request returns 401, then use an assigned code to verify app help, a general plant question, one short recording, and speech playback. Review timing, status, and usage counts in the function log. Check Sarvam's usage dashboard before giving out tester codes.

For the HTTPS API, send the tester code as `Authorization: Bearer ...`. All routes are POST and use the language codes `en-IN`, `hi-IN`, `te-IN`, `ta-IN`, and `ml-IN`.

| Path under `/v1/assistant` | Request | Success |
| --- | --- | --- |
| `/chat` | JSON with `language`, `question`, up to four `history` messages, and optional `result` context | JSON with `reply` and optional `action` |
| `/transcribe` | Up to 20 seconds of mono 16 kHz 16-bit PCM WAV, with the `X-Vriksha-Language` header | JSON with `transcript` |
| `/speak` | JSON with `language` and up to 500 characters of `text` | `audio/wav` |

The Lambda uses Sarvam's [Chat Completion V1](https://docs.sarvam.ai/api-reference/chat/chat-completions-v1) for the Conversations model. The deployed assistant stores counters in DynamoDB. Audio and chat content go to Sarvam for the requested operation. Application logs contain request status, timing, and usage counts.
