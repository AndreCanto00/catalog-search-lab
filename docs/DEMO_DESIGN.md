# Demo design

## Idea

Subject: a cutting mat, where catalog pages are laid out by hand. Audience: an engineer or recruiter
with two minutes. The page has one job: judge whether the match is the same product. So the photo
you search with and the match lie side by side at equal size, also on a phone. The other matches
form a contact sheet below, and their numbers are the real ranks.

Signature: the printed scale under the two photos. Each stroke is one match at its real similarity,
so a clear winner and a near tie look different. A sentence above it says the same in words. The
scale runs from the weakest to the strongest match shown, not from 0 to 1.

Yellow marks the match being compared, in the sheet and on the scale, and nothing else. The type is
the system font for controls and text, and Archivo Narrow 600 for headings and ranks. The font file
is served locally under the SIL Open Font License.

The first design was a photographer's light table with a grease-pencil ring. It was replaced because
the ring only decorated the choice, while the scale explains it.

## Applied guidance

| Source | Guideline | Decision |
| --- | --- | --- |
| Apple HIG, `searching.md` | Give important search a primary position; suggest searches | The photo and the description come first. Four examples come from the validation split. |
| Apple HIG, `layout.md` | Group related items; keep functions the same at every size | The comparison is one framed area. On a phone only the order below the photos changes. |
| Apple HIG, `drag-and-drop.md` | Offer alternatives; show where a drop is accepted | Choose, drop or paste. The photo area is outlined during a drag. |
| Apple HIG, `color.md` | Do not use one color for different things, or color alone | The selection also has the word "Comparing", a taller stroke with its rank, and `aria-pressed`. |
| Apple HIG, `dark-mode.md` | Respect the system setting; soften white image backgrounds | No theme switch. The mat gets darker and photos are blended onto light gray. |
| Apple HIG, `loading.md`, `feedback.md` | Show status near the content; say why an action failed | Old results dim during a search. Errors name the next step and offer "Try again". |
| Apple HIG, `accessibility.md` | Scalable text, contrast, control size | Sizes in rem, 44-pixel controls, ratios below. |
| Anthropic `frontend-design` | Ground the look in the subject; one bold element | The mat comes from catalog work. The scale is the bold element and shows real data. |
| Anthropic `frontend-design` | Write from the user's side | "Looks and meaning" and "Shared words" instead of vector and lexical score. |

This is a web page, so Apple's platform conventions such as tab bars do not apply. The project does
not use Apple, Anthropic or Amazon branding, apart from the required data credit.

## Checks

Run on 2026-12-20 in headless Chrome against the real service:

| Check | Result |
| --- | --- |
| Horizontal overflow at 1280, 768, 390 and 320 px, and at 320 px with 200% text | None |
| Screenshot at 320 px with 200% text | First version cut product names and the text field; fixed |
| Keyboard only: search, select the second match, start an example | Works; after an example, focus moves to the match heading |
| Controls below 44 px high at 390 px | None |
| Empty search, unreadable file, HTTP 413, 500 and 503, network failure | Specific message each; "Try again" recovers |
| Product names unavailable | Notice shown, ranking still usable |
| Photo removed | Back to the examples, and the change is announced |
| Reduced motion | The scale changes without animation |
| Lowest text contrast | 6.4:1 light, 10.5:1 dark |
| Control borders | 4.3:1 light, 7.1:1 dark |

The HTTP and network failures were simulated in the browser. Not checked: a screen reader, Safari
and Firefox.
