"""Convert discord.py Message objects to export-format dicts.

This is the only module that depends on discord.py types. Everything
downstream uses plain dicts via existing pipeline functions.
"""

import discord


def message_to_export_dict(message: discord.Message) -> dict:
    """Convert a discord.py Message to the dict format used by Discord exports.

    The returned dict is compatible with pipeline utilities (get_author_id,
    is_bot, is_valid_message_type, etc.) and ReplyPredictor.predict().
    """
    # Map discord.py MessageType to export string
    if message.type == discord.MessageType.reply:
        msg_type = "Reply"
    else:
        msg_type = "Default"

    # Build author dict
    author = {
        "id": str(message.author.id),
        "name": message.author.name,
        "isBot": message.author.bot,
    }
    if message.author.display_name != message.author.name:
        author["nickname"] = message.author.display_name

    # Build reference dict for replies
    reference = None
    if message.reference and message.reference.message_id:
        reference = {"messageId": str(message.reference.message_id)}

    # Build attachments list
    attachments = [
        {"contentType": a.content_type or ""}
        for a in message.attachments
    ]

    # Build embeds list
    embeds = [e.to_dict() for e in message.embeds]

    # Build stickers list
    stickers = [{"name": s.name} for s in message.stickers]

    # Build mentions list
    mentions = [{"id": str(m.id)} for m in message.mentions]

    result = {
        "id": str(message.id),
        "type": msg_type,
        "content": message.content,
        "timestamp": message.created_at.isoformat(),
        "author": author,
        "mentions": mentions,
        "attachments": attachments,
        "embeds": embeds,
        "stickers": stickers,
    }

    if reference:
        result["reference"] = reference

    return result
