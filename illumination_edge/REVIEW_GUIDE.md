# Study 3 review guide: precision failures (development data)

**Pages** (`outputs/precision_char/review/`):

| page | items | storage key |
|---|---|---|
| `review_dev.html` | dev, 378 (discovery) | `precision_review_v1__dev` |
| `review_15.html` | the 15, 552 (confirmation) | `precision_review_v1__15` |
| `review_15_subset40.html` | the 15, random 40 % subset, 220 | `precision_review_v1__15_subset40` |

- Do the dev page first.
- Item ids are stable across regenerations, so saved answers stay attached to the same items.
- The subset page shares item ids with the full page. Answers on either merge cleanly; the pages do not share storage.
- **Each item is a case or a control, shuffled and unlabelled.** The page shows no detector output and no harm status.
- **The pair:** patch **A** is green, patch **B** is magenta, the white line joins them, and the **yellow ring is the
  located edge** (from the pair's luminance profile).
- **Every field has a "?" in the page** showing its definition, its decision rules and, where useful, an anchor example
  crop. The examples illustrate the field; they are not an answer key.
- **Keys:** ← / → to move, `n` for the next unreviewed item.
- **Save:** "export CSV" when done; "save JSON" / "load JSON" for backups. Put exported CSVs in
  `outputs/precision_char/review/exports/`; `precision_char.py merge` joins them with the key.

**Shown per item:**
- stem and pair id;
- **darker side** (A or B, by mean log luminance of the patches);
- Mapillary class of A / B;
- z / p, |dpar|, transition width, chroma gap (pair D), band width, texture roughness A / B;
- the geom_v1_1 depth and normal profile along the extended segment.

## Fields

### Physical structure
What physical thing makes the boundary at the yellow ring? Pick the most specific option.

| option | use when |
|---|---|
| panel seam | the joint between two panels (cladding, doors, box panels) |
| trim | a moulding or edge strip along an object |
| frame | a border around a region (sign frame, sticker border, window frame) |
| sign | the face of a sign or label |
| paint marking | paint on a surface (road or kerb paint, lines, symbols) |
| brick-mortar | masonry joints |
| tile tone | tone differences between tiles or paving units |
| recess or corner shading | a surface turning into a recess or corner, darker by orientation |
| attached shadow | the surface itself turns away from the light (no separate occluder) |
| reflection edge | the edge of a specular highlight or reflected scene |
| vegetation or texture boundary | grass types, foliage edges, textured fills |
| **object / occlusion boundary** | one object in front of another (the outline of a box, pole or kerb top against the road) |
| other | none fits; say what in the note |

- If two apply (a frame that is also a seam), pick the one that explains the colour or brightness change and name the
  other in the note.
- **Examples (anchors):**
  - 076 1794166726029: frame / sticker border on the signal box;
  - 076 1794166666312: crosswalk paint on asphalt;
  - 076 1794166588871: the box base against the plinth (object / occlusion boundary).

### Bare metal or glass on either side (separate flag)
- **Yes** if either patch, or the surface right at the boundary, is bare (unpainted) metal, chrome or glass.
- **Painted metal counts as paint: no.**

### Label check
What really causes the change between A and B?

| option | definition |
|---|---|
| true material under the same light | Different materials. **"Same light" = the same illumination state AND a similar surface orientation on both sides.** |
| **material + geometry (different objects or orientations)** | Different objects or surface orientations, such as a box face vs the pavement, or a wall vs the ground. |
| shading or attached shadow | The same surface turning away from the light. |
| cast shadow | An occluder blocks the light on one side. |
| reflection | A specular highlight or mirrored scene on one side. |
| unsure | |

- If a material change and a cast shadow coincide, pick **cast shadow** and note the material change.

### Groove or seam at the boundary
- **Yes:** a thin dark line (crack, joint, panel gap) exactly at the boundary.
- **No:** a wide shadow band is not a groove.

### Boundary: sharp / diffuse
- **Sharp:** the change happens within about 2 px at the close crop's scale.
- **Diffuse:** a gradual transition (a soft shadow edge, a blurred mark).

### Same plane on both sides
- **Yes:** A and B are on the same flat surface and orientation (both on the road, both on one wall face).
- **No:** a kerb top vs the road, or a box face vs the pavement.

### Orientation vs the scene's structural directions

| option | definition |
|---|---|
| aligned | Along **any structural direction in that part of the scene**: facade horizontals and verticals, stair or ramp slope, rails, kerbs, paving and road axes. |
| oblique | Along **none** of them. This is typical of cast shadows, whose direction follows the sun. |
| curved / irregular | No straight run over the close crop. |

### Repetition or closure (judge on the context crop)

| option | definition |
|---|---|
| repeated | **Parallel copies of the same edge nearby** (stripes, tiles, panel seams, rails). |
| closed shape | The boundary **closes on itself around a region** (a sign, a patch, a manhole). |
| both | Repeated closed shapes (tiles). |
| neither | |

### Visible occluder
- For **shadow-like edges:** is there an object in view that could cast this edge? Answer yes / no / unsure.
- **n/a (outline of an object or material region):** the edge is an outline, so the question does not apply.

### Sunlight fields (relative to the darker side, shown on the page)
The **darker side** is the patch, A or B, with the lower mean log luminance. The page shows it next to each of these
questions.
- **Darker side in direct sunlight:** is it lit by the sun, not in a cast shadow and not turned away? Compare with nearby
  surfaces that are surely sunlit.
- **Darker side's material visible in shadow elsewhere:** does the same material appear in a clear cast shadow somewhere
  else in the context crop?
- **Brighter side brighter than any sunlit surface of the darker side's material:**
  - **Yes** means the brighter side cannot be the darker material in sun, which implies a material change.
  - **Unsure** if no sunlit sample of the darker material is visible.

### Free note
Anything that does not fit, a second structure, or why you chose "unsure".
