# Demo design

## Idea

Subject: a photographer's light table. Audience: an engineer or recruiter with two minutes.
The page has one job: judge whether the match is the same product. So the query and the best match
sit side by side at equal size, and the other matches form a contact sheet below. The frame numbers
are the real ranks.

Signature: the compared frame is circled with one grease-pencil stroke, as on a printed contact
sheet. Everything else stays quiet. The mark color means "selected or actionable" and nothing else.

The type is the system font for controls and text, and Archivo Narrow 600 for headings and frame
numbers, after the condensed lettering on film edges. The font file is served locally under the SIL
Open Font License.

## Applied guidance

| Source | Guideline | Decision |
| --- | --- | --- |
| Apple HIG, `searching.md` | Give important search a primary position; suggest searches | The form is first. Four examples come from the validation split. |
| Apple HIG, `color.md` | Do not use one color for different things, or color alone | One accent. The selection also has a ring, the word "Comparing" and `aria-pressed`. |
| Apple HIG, `dark-mode.md` | Respect the system setting; soften white image backgrounds | No theme switch. Photos are blended onto a light gray in dark mode. |
| Apple HIG, `loading.md`, `feedback.md` | Show status near the content; say why an action failed | Old results dim during a search. Errors name the next step and offer "Try again". |
| Apple HIG, `accessibility.md` | Scalable text, contrast, control size | Sizes in rem, 44-pixel controls, ratios below. |
| Anthropic `frontend-design` | Ground the look in the subject; avoid the three default looks; one bold element | Cool neutral table, not cream, black or newsprint. The ring is the only decoration. |
| Anthropic `frontend-design` | Write from the user's side | "Looks and meaning" and "Shared words" instead of vector and lexical score. |

This is a web page, so Apple's platform conventions such as tab bars do not apply. The project does
not use Apple, Anthropic or Amazon branding, apart from the required data credit.

## Checks

Run on 2026-12-20 in headless Chrome against the real service:

| Check | Result |
| --- | --- |
| Horizontal overflow at 1280, 390, and 320 px with 200% text | None |
| Keyboard only: search, select the second match | Works; focus moves to the results heading |
| Controls below 44 px high at 390 px | None |
| Empty search, unreadable file, HTTP 503, HTTP 500, network failure | Specific message each; recovery works |
| Product names unavailable | Notice shown, ranking still usable |
| Reduced motion | The ring appears without animation |
| Lowest text contrast | 6.6:1 light, 8.3:1 dark |
| Control borders | 3.8:1 light, 5.3:1 dark |

Not checked: a screen reader, Safari and Firefox.
