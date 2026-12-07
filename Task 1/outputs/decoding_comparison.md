# GPT-2 Fine-Tuning & Decoding Comparison Report

## 1. Validation Perplexity (Base vs. Fine-Tuned)

| Model | Validation Loss | Validation Perplexity |
| --- | ---: | ---: |
| Base `gpt2` | 5.5916 | 268.17 |
| Fine-Tuned `gpt2-finetuned` | 3.9231 | 50.56 |

**Perplexity Reduction:** `81.15%` on 15 held-out validation entries.

## 2. Decoding Strategies Comparison

### Prompt 1
```text
[Entry #116 | Sector: Eclipse Observatory]
Observation:
```

#### Base GPT-2 (Combined Top-K + Top-P)
```text
[Entry #116 | Sector: Eclipse Observatory]
Observation: The moon is very close to the center of this field. I have not seen a meteorite as big or large as that one so far in our Solar System (except for what we observe on Earth). There has been only 5 meteors found, but there are at least 6 other known such events; some could be caused by asteroids and comets. In addition to these many more things out there, it will also bring us another new feature which may become clearer if you look carefully around your Sun
```

#### Fine-Tuned GPT-2 — Greedy Search
```text
[Entry #116 | Sector: Eclipse Observatory]
Observation: Spectacular solar arrays sweep across the sky like a single beam of light. The telescope's instruments record the faint hum of the sun's magnetic field, while the telescope's instruments record the faint hum of the moon's magnetic field.
Reflection: Every telescope is a mirror of the sky, a mirror of the sky that shines only when the sun shines.
```

#### Fine-Tuned GPT-2 — Beam Search (beams=5, no_repeat_ngram=2)
```text
[Entry #116 | Sector: Eclipse Observatory]
Observation: Spectacles cast a faint blue glow across the sky as the sun rises above the horizon.
Reflection: Light shines only when it feels right.
```

#### Fine-Tuned GPT-2 — Top-K Sampling (k=50, temp=0.8)
```text
[Entry #116 | Sector: Eclipse Observatory]
Observation: Flares bounce off glass columns halfway between beams, absorbing shadows as light passes along them.
Reflection: Light shines through the clouds like clouds that are still damp enough that only an ill-suited beacon can return.
Reflection: A single observation and a long night will never change the shape of time.
```

#### Fine-Tuned GPT-2 — Top-P Nucleus Sampling (p=0.92, temp=0.8)
```text
[Entry #116 | Sector: Eclipse Observatory]
Observation: Flares bounce off spindly lanterns across the sunlit room while a dim light feeds a flat sunlit lantern toward the lunar surface.
Reflection: Light shines only where the field and sky meet.
```

#### Fine-Tuned GPT-2 — Top-K + Top-P + Temperature + Mild Repetition Penalty
```text
[Entry #116 | Sector: Eclipse Observatory]
Observation: Flares bounce off glass columns that drift silently across the sun. Thick air compresses slowly against a flat roof, leaving dust trails behind their sharp edges. Bright stars ripple in silent waves along an arched beam of white starlight; pale bands trace faint echoes like tiny pebbles inside water pools.
```

### Prompt 2
```text
[Entry #117 | Sector: Sapphire Tidal Lock]
Observation:
```

#### Base GPT-2 (Combined Top-K + Top-P)
```text
[Entry #117 | Sector: Sapphire Tidal Lock]
Observation: While the sun is in the upper reaches of a high, black water column, an unusual phenomenon occurs. The blue liquid glows like red light and then it gradually passes through two or three distinct layers until it appears to be at least as bright as that seen by humans—which means you're not seeing anything beyond what's visible on Earth; if you were looking for any indication of this we would have found no sign of life there (although many people may know better than to expect such things).
```

#### Fine-Tuned GPT-2 — Greedy Search
```text
[Entry #117 | Sector: Sapphire Tidal Lock]
Observation: Copper-colored granite boulders rise from the water like a spring tide. A small wooden gate opens onto the narrow channel, revealing a narrow channel that runs through the granite.
Reflection: The sea is a gentle reminder of the calm that keeps the water steady.
```

#### Fine-Tuned GPT-2 — Beam Search (beams=5, no_repeat_ngram=2)
```text
[Entry #117 | Sector: Sapphire Tidal Lock]
Observation: Dry granite boulders hang low above the water's surface, waiting for the tide to return.
Reflection: Water is the most precious thing in the world.
```

#### Fine-Tuned GPT-2 — Top-K Sampling (k=50, temp=0.8)
```text
[Entry #117 | Sector: Sapphire Tidal Lock]
Observation: Thin-mouthed cedar needles lean against black granite and stone walls, slowing the wind from a steady low as dusk begins to rise. Streams of soft sand drop into the hollow at the foot of the gate.
Reflection: The best part of doing business indoors, even in the warmest days, is not the window; the best part is finding the silence.
```

#### Fine-Tuned GPT-2 — Top-P Nucleus Sampling (p=0.92, temp=0.8)
```text
[Entry #117 | Sector: Sapphire Tidal Lock]
Observation: Thin-mouthed rust moss rustles under high brass gears through misty crevasses. Copper wire slides slowly along the polished granite wall across narrow pebbles that curl beneath the updrafts.
Reflection: Water is often better than glass when it comes from the right source.
```

#### Fine-Tuned GPT-2 — Top-K + Top-P + Temperature + Mild Repetition Penalty
```text
[Entry #117 | Sector: Sapphire Tidal Lock]
Observation: Thin-rimmed emeralds catch the sky while low blue water slides smoothly into smooth, damp granite crevices. Sunlight rises quickly across narrow stone lanes that drift silently beneath a bright green misting moon overhead. Drywall is lined with small bands of copper shavings and silver bars around polished glass shards.
```

### Prompt 3
```text
[Entry #118 | Sector: Clockwork Greenhouse]
Observation:
```

#### Base GPT-2 (Combined Top-K + Top-P)
```text
[Entry #118 | Sector: Clockwork Greenhouse]
Observation: The first time I saw the two halves of a giant spore-covered creature, it was nearly as large as my head. It's size and shape is very impressive for its age. While there are some small creatures like this on Earth, they're not really big enough to be called giants... well at least we know how long before humans can get into space.... or even just one that has wings."

"Do you want me to go back in your world?"
 (Neutral
```

#### Fine-Tuned GPT-2 — Greedy Search
```text
[Entry #118 | Sector: Clockwork Greenhouse]
Observation: Copper-roofed windows mirror the crisp morning air of the courtyard, while the air is crisp and clear.
Reflection: Every room is a mirror of its own inner light.
```

#### Fine-Tuned GPT-2 — Beam Search (beams=5, no_repeat_ngram=2)
```text
[Entry #118 | Sector: Clockwork Greenhouse]
Observation: Copper-roofed brass doors open into a narrow corridor that leads into the courtyard. A small wooden door slides shut behind a wooden gate.
Reflection: Every room has its own room, and every room must be open to the outside world.
```

#### Fine-Tuned GPT-2 — Top-K Sampling (k=50, temp=0.8)
```text
[Entry #118 | Sector: Clockwork Greenhouse]
Observation: Brass trunks slide across the wooden flooring of the room, their polished brass strings moving slowly into the small clump of wood. Light from the lantern rises above the brass window, filling it with bright moonlight.
Reflection: Every brick must be polished before it becomes a stone.
```

#### Fine-Tuned GPT-2 — Top-P Nucleus Sampling (p=0.92, temp=0.8)
```text
[Entry #118 | Sector: Clockwork Greenhouse]
Observation: Linen glows bright red with lamp-light dimming amber sparks when wet glass hooks into warm amber coils. Moths latch softly into the rickety shingles and head-lamp kegs before nightfall. Copper's crisp copper grates smell like rust dust from the thirteenth century's twilight escorting long illuminations through gold channels.
Reflection: All the bridges hold the balance that keeps each little hearth steady.
```

#### Fine-Tuned GPT-2 — Top-K + Top-P + Temperature + Mild Repetition Penalty
```text
[Entry #118 | Sector: Clockwork Greenhouse]
Observation: Brass trays slide across the wooden flooring of a room that looks like it's made out of glass. The steel door slides shut behind us and we climb into our living room, filling only narrow windows with quiet night air before sunset.
```
