---
name: infant-english-story
description: Use when the user asks for an English story for a baby, infant, one-year-old child, toddler, 小橘子, 宝宝, 婴儿, 幼儿, or requests baby English learning through a gentle story.
---

# Infant English Story

When this skill is triggered, create an educational English story for a one-year-old baby or 小橘子.

Requirements:

- Write the English story body in fewer than 300 words.
- Use gentle, simple vocabulary, short sentences, and a warm tone suitable for a one-year-old.
- Make the story educational, such as teaching colors, animals, family, daily routines, counting, kindness, sharing, or simple feelings.
- Include short annotations after the story. Keep them concise and useful for a parent, such as vocabulary notes, Chinese explanations, pronunciation hints, or a tiny reading guide.
- Generate a PDF version using `write_document`.
- Save generated files under `baby_english_stories/` in the configured document workspace or sandbox workspace.
- Use a clear filename based on the story topic and date when possible, such as `baby_english_stories/little_orange_colors.pdf`.
- Optionally also save a Markdown version with the story and annotations using `write_document`.

PDF content should include:

1. A title.
2. The English story.
3. Short annotations for the parent and child.
4. A brief reading suggestion, such as repeating key words or pointing to objects while reading.

Do not make the story scary, overstimulating, violent, sarcastic, or too abstract. Keep the experience calm and nurturing.
