#!/usr/bin/env python3
"""Shared formatting utilities for Discord training data.

This module centralizes message formatting logic used by both training
data extraction and inference preview to ensure consistency.
"""

import re


# URL pattern for detecting links in message content
URL_PATTERN = re.compile(
    r'(?:'
    r'https?://[^\s<>"\')]+|'           # http:// or https://
    r'//[^\s<>"\')]+|'                   # protocol-relative //
    r'www\.[^\s<>"\')]+|'                # www.example.com
    r'discord\.(?:gg|com)/[^\s<>"\')]+|' # Discord invite/links
    r'\[[^\]]+\]\([^)]+\)'               # Markdown [text](url)
    r')',
    re.IGNORECASE
)

# Pattern to detect messages that are only attachment indicators
MEDIA_ONLY_PATTERN = re.compile(r'^\s*(\[(image|video|file|link|sticker)\]\s*)+$')


def get_author_name(message: dict) -> str:
    """Get the author's display name."""
    author = message.get("author", {})
    return author.get("nickname") or author.get("name", "Unknown")


def get_author_id(message: dict) -> str:
    """Get the author's user ID."""
    return message.get("author", {}).get("id", "")


def is_bot(message: dict) -> bool:
    """Check if a message was sent by a bot."""
    return message.get("author", {}).get("isBot", False)


def get_attachment_indicators(message: dict) -> str:
    """Get attachment indicator strings for a message.

    Returns indicators like [image], [video], [file], [link], [sticker]
    based on the message's attachments, embeds, and stickers.
    """
    indicators = []

    # Check attachments
    for attachment in message.get("attachments", []):
        content_type = attachment.get("contentType", "")
        if content_type.startswith("image/"):
            indicators.append("[image]")
        elif content_type.startswith("video/"):
            indicators.append("[video]")
        else:
            indicators.append("[file]")

    # Check embeds (link previews, etc.)
    if message.get("embeds"):
        indicators.append("[link]")

    # Check stickers
    if message.get("stickers"):
        indicators.append("[sticker]")

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for ind in indicators:
        if ind not in seen:
            seen.add(ind)
            unique.append(ind)

    return " ".join(unique)


def format_message_content(message: dict) -> str:
    """Format a message's content with attachment indicators.

    Combines the text content with any attachment indicators.
    """
    content = message.get("content", "")
    indicators = get_attachment_indicators(message)

    if indicators:
        if content:
            return f"{content} {indicators}"
        return indicators
    return content


def format_context_line(author: str, content: str, is_reply_target: bool = False) -> str:
    """Format a single context line in 'Author: content' format.

    Args:
        author: The author's display name
        content: The message content (with indicators if applicable)
        is_reply_target: If True, prefix with [replying to] marker

    Returns:
        Formatted line like "Author: content" or "[replying to] Author: content"
    """
    if is_reply_target:
        return f"[replying to] {author}: {content}"
    return f"{author}: {content}"


def is_low_quality_context(content: str) -> bool:
    """Check if message has little conversational value.

    Returns True for:
    - Empty messages
    - Messages that are only attachment indicators
    - Messages that are primarily URLs (with optional [link] indicator)

    Used to filter out contexts that won't help the model learn
    meaningful conversational patterns.
    """
    if not content or not content.strip():
        return True

    # Only attachment indicators
    if MEDIA_ONLY_PATTERN.match(content):
        return True

    # Remove attachment indicators and URLs, check what's left
    stripped = content
    stripped = re.sub(r'\[(image|video|file|link|sticker)\]', '', stripped)
    stripped = URL_PATTERN.sub('', stripped)
    stripped = stripped.strip()

    # If nothing meaningful remains, it's low quality
    return len(stripped) < 5


def contains_url(content: str) -> bool:
    """Check if content contains any URLs or hyperlinks."""
    if not content:
        return False
    return bool(URL_PATTERN.search(content))


def format_context_messages(
    context: list,
    user_id: str = None,
    display_name: str = None,
    name_map: dict[str, str] = None,
) -> str:
    """Format a list of ContextMessage objects into a conversation string.

    If user_id is provided and a message's author_id matches, the author name
    is replaced with display_name so the model sees a consistent name for the
    target user (matching the prompt's "Respond as {name}:" cue).

    For other users, if name_map is provided and the author_id is found,
    the author name is replaced with the mapped display name for consistency
    between training and inference.

    Args:
        context: List of ContextMessage objects (from sample.py)
        user_id: Target user's Discord ID (for name substitution)
        display_name: Name to substitute for matching author_id
        name_map: User ID → display name mapping for non-target users

    Returns:
        Newline-joined formatted context lines
    """
    if not context:
        return ""

    lines = []
    for msg in context:
        author = msg.author
        if user_id and display_name and msg.author_id == user_id:
            author = display_name
        elif name_map and msg.author_id in name_map:
            author = name_map[msg.author_id]
        lines.append(format_context_line(
            author=author,
            content=msg.content,
            is_reply_target=msg.is_reply_target,
        ))
    return "\n".join(lines)


def format_prompt(context_text: str, model_config, channel_name: str = None) -> str:
    """Assemble the full structured user prompt from context and config.

    Used by both training conversion and inference to ensure format consistency.
    Delegates to model_config.render_prompt() which owns the full template.

    Args:
        context_text: Pre-formatted context lines ("Author: message" per line)
        model_config: ModelConfig instance (for prompt template and display_name)
        channel_name: Optional channel name for {channel} placeholder

    Returns:
        The full structured prompt string
    """
    return model_config.render_prompt(context_text, channel_name)
