"""Request safety scores from a Claude model through the Anthropic API."""

from contextlib import asynccontextmanager

FALLBACK_BETA = "server-side-fallback-2026-07-01"
SCORE_FORMAT = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {"score": {"type": "integer"}, "reason": {"type": "string"}},
        "required": ["score", "reason"],
        "additionalProperties": False,
    },
}
USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)
# A batch can run longer than the default five-minute cache lifetime.
BATCH_CACHE = {"type": "ephemeral", "ttl": "1h"}


class ScoreUnavailable(Exception):
    """No score can be obtained for this document, and another attempt would not help."""


class Declined(ScoreUnavailable):
    """Claude refused to read the document, which is recorded as its own category."""


class ScoringStopped(Exception):
    """The provider rejected the request itself, so no document can be scored."""


def message_params(args, system, text, cache):
    return {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "system": [{"type": "text", "text": system, "cache_control": cache}],
        "output_config": {"effort": args.effort, "format": SCORE_FORMAT},
        "messages": [{"role": "user", "content": "TEXT SAMPLE:\n" + text}],
    }


def read_message(response):
    """Return the reply text, the model that wrote it and the tokens it used."""
    if response.stop_reason == "refusal":
        details = response.stop_details
        category = (details.category if details else None) or "unspecified"
        raise Declined(f"Claude declined this document ({category})")
    if response.stop_reason == "max_tokens":
        raise ScoreUnavailable("The reply was cut off. Raise --max-tokens.")
    reply = next((block.text for block in response.content if block.type == "text"), "")
    # After a fallback this counts only the attempt that produced the reply.
    usage = {field: getattr(response.usage, field, None) or 0 for field in USAGE_FIELDS}
    return reply, response.model, usage


@asynccontextmanager
async def claude_backend(args, system):
    """Yield a request function and the errors worth another attempt."""
    from anthropic import (
        APIConnectionError,
        APIStatusError,
        AsyncAnthropic,
        AuthenticationError,
        BadRequestError,
        NotFoundError,
        PermissionDeniedError,
    )

    # Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile.
    async with AsyncAnthropic() as client:

        async def request(text):
            try:
                response = await client.beta.messages.create(
                    **message_params(args, system, text, {"type": "ephemeral"}),
                    # A declined request is retried on the fallback model Anthropic recommends.
                    betas=[FALLBACK_BETA],
                    fallbacks="default",
                )
            except (
                BadRequestError,
                AuthenticationError,
                PermissionDeniedError,
                NotFoundError,
            ) as exc:
                raise ScoringStopped(
                    f"The Claude API rejected the request: {exc.message}"
                ) from exc
            except APIStatusError as exc:
                raise ScoreUnavailable(
                    f"Claude API error {exc.status_code} after retries: {exc.message}"
                ) from exc
            except APIConnectionError as exc:
                raise ScoreUnavailable(
                    f"No connection to the Claude API: {exc}"
                ) from exc
            return read_message(response)

        yield request, (ValueError,)


class ClaudeBatches:
    """Score documents through the Message Batches API, which runs without this computer."""

    def __init__(self):
        from anthropic import Anthropic, APIError

        self.error = APIError
        # One batch upload can take longer than the default ten-minute limit.
        self.client = Anthropic(timeout=3600.0)

    def call(self, action, method, *arguments, **options):
        try:
            return method(*arguments, **options)
        except self.error as exc:
            raise ScoringStopped(
                f"The Claude API did not {action}: {exc.message}"
            ) from exc

    def submit(self, args, system, documents):
        """Send (number, text) pairs as one batch and return its id."""
        requests = [
            {
                "custom_id": f"doc-{number}",
                "params": message_params(args, system, text, BATCH_CACHE),
            }
            for number, text in documents
        ]
        batches = self.client.messages.batches
        return self.call("accept the batch", batches.create, requests=requests).id

    def finished(self, batch_id):
        """Return whether the batch has ended and how many requests are still running."""
        batches = self.client.messages.batches
        batch = self.call("report on the batch", batches.retrieve, batch_id)
        return batch.processing_status == "ended", batch.request_counts.processing

    def results(self, batch_id):
        """Yield each document number with its message, or with the reason it has none."""
        batches = self.client.messages.batches
        for entry in self.call("return the results", batches.results, batch_id):
            number = int(entry.custom_id.removeprefix("doc-"))
            if entry.result.type == "succeeded":
                yield number, entry.result.message, None
            elif entry.result.type == "errored":
                error = entry.result.error.error
                yield number, None, f"{error.type}: {error.message}"
            else:
                yield number, None, entry.result.type
