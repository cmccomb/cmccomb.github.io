# Changelog

Site releases use `MAJOR.MINOR.PATCH` versions, beginning with `0.1.0`.
Earlier tags and releases remain available in GitHub history.

## [0.4.2] - 2027-01-02

### Data

- Refresh map neighborhoods, topic labels, and bibliographic metadata for 267
  publications from dataset commit `b45244609759`.

## [0.4.1] - 2026-11-27

### Improved

- Prepare the Explore publications scripts and data while the loaded homepage
  sits idle. Keep the initial profile lightweight and render the list or map on
  entry. Skip background loading when the browser reports Data Saver or 3G
  speeds and below.

## [0.4.0] - 2026-11-26

### Added

- Add Fit map to show the whole collection within a small viewport. Toggle
  it off to return to the scrollable map at its previous position.

### Improved

- Use a static map backdrop and a compact bibliography on the homepage.
  Load D3, the publication browser, and the full snapshot when someone opens
  the browser or follows a publication link.

## [0.3.1] - 2026-11-26

### Updated

- Place Explore publications beneath the recent papers and tighten the padding
  inside both homepage cards. Keep the control on the profile when recent
  papers are unavailable.

## [0.3.0] - 2026-11-25

### Added

- Show a new sample of up to three recent publications on every homepage load.
  The publication card matches the profile card's height on desktop and stacks
  beneath it on phones. Paper titles open the full publication details.
- Link to the site's GitHub repository in the footer.

## [0.2.20] - 2026-11-22

### Updated

- Replace the public CV with the current external, detailed build. The complete
  professional record remains available while internal enrollment, evaluation,
  response-count, and grant-finance fields are omitted.
- Calculate reverse-numbered publication and mentorship identifiers from their
  source entries so new records cannot leave the displayed totals out of sync.

### Fixed

- Update Addressable to 2.9.2 to incorporate the current URI parsing and
  regular-expression denial-of-service security fixes.

## [0.2.19] - 2026-10-30

### Improved

- Use the clearer, editorially reviewed “robust design” name for the two
  closely related Stackelberg game papers. Their separate map positions and
  publication records are unchanged.
- Reserve visible map and downloadable-figure labels for neighborhoods with
  at least three publications. Smaller groups still appear as interactive
  papers, with their neighborhood name in paper details and accessible text.

## [0.2.18] - 2026-10-30

### Improved

- Split visually disconnected publication neighborhoods when the proposed
  groups also separate in the source embeddings. The two Stackelberg game
  papers now form their own neighborhood instead of pulling the reinforcement
  learning label into an unrelated area.
- Search publication text rather than assigning every paper its neighborhood
  name as a search term. Describe the displayed name as a map neighborhood in
  paper details and accessible labels.
- Lower the smallest visible citation bubble on the interactive map and in
  downloadable figures, while retaining a 24-pixel interaction target and
  collision clearance on the site.

### Data

- Rebuild the 267-paper map from the same pinned publication dataset with
  fifteen reviewed neighborhoods and unchanged publication coordinates.

## [0.2.17] - 2026-10-29

### Fixed

- Replace rectangular LinkedIn banner photo clearance with a circular area
  and smoothly adapted positions, removing the flat row of displaced bubbles
  while keeping papers and labels clear of the profile photo.

## [0.2.16] - 2026-10-29

### Improved

- Automatically split topic groups containing more than one eighth of the
  publication collection, using semantic similarity and visual proximity with
  upper size limits and a minimum child size.
- Derive fourteen topic titles from the resulting groups without manual
  overrides, preserving the existing t-SNE positions and overlap prevention.

## [0.2.15] - 2026-10-29

### Improved

- Derive ten topic groups in semantic PCA space with 100 K-means starts,
  independently of the two-dimensional display.
- Retune t-SNE with normalized PCA preprocessing, cosine distance, a full-PCA
  initialization, perplexity 40, and 2,000 iterations after a same-input review.
- Record projection settings and original-space quality diagnostics, and
  regenerate the map from the same pinned 267-paper dataset.

## [0.2.14] - 2026-10-29

### Fixed

- Remove the legend from LinkedIn profile banners in both themes and restore
  it to the social landscape maps.

## [0.2.13] - 2026-10-29

### Fixed

- Version map gallery previews and download links so browsers request the
  current images after a site release.

## [0.2.12] - 2026-10-29

### Improved

- Remove the legend from social landscape map downloads in both themes, letting
  the publication map fill the space.

## [0.2.11] - 2026-10-29

### Fixed

- Reserve space around topic labels in the interactive publication map and
  settle bubbles around those obstacles, keeping every topic visible without
  label/bubble or bubble/bubble overlaps after resizing.

## [0.2.10] - 2026-10-29

### Improved

- Derive complete publication topic titles automatically from paper-level
  title and abstract evidence, preserving hyphenated terms and pooling word
  variants without allowing repeated mentions to dominate.
- Prefer supported complete phrases and assign distinct titles using their
  relative scores. Regenerate all twelve topics with this method.
- Remove manual topic overrides and display aliases, record title provenance,
  and verify that committed titles can be reproduced automatically.

## [0.2.9] - 2026-10-29

### Fixed

- Rename the mixed AI design cluster “AI for engineering design.”
- Restore the publication-map topic label appearance and placement from before
  the previous release.

## [0.2.8] - 2026-10-29

### Improved

- Make publication topic labels smaller and subtler, place them clear of map
  circles, and display “Vision + language” for the vision-language topic.

## [0.2.7] - 2026-10-29

### Fixed

- Resolve duplicate publication topic labels automatically during graph refreshes.

### Data

- Refresh the publication graph with 267 publications from dataset commit `0359eb8a8a1c`.

## [0.2.6] - 2026-10-22

### Fixed

- Space the citation legend circles evenly between their outlines, including
  when the map resizes.

## [0.2.5] - 2026-10-22

### Fixed

- Give the mixed design-methods publication group a distinct reviewed topic,
  leaving “additive manufacturing” on the group where it is more representative.
- Reject duplicate topic names during graph generation and snapshot validation
  so a future refresh requires review before publication.

### Improved

- Show each publication's title and year in map tooltips without repeating its
  topic; keep topics available in map labels, accessible names, list, details,
  and search.
- Make highly cited publications modestly larger in the interactive map and
  downloadable figures while preserving the existing minimum circle size.

## [0.2.4] - 2026-10-02

### Data

- Publish the October quarterly graph refresh with 262 publications.
- Replace the incomplete “market in” topic with the reviewed “design decisions” label.

### Maintenance

- Advance the site release with future publication data refreshes, and require
  a new version whenever the committed graph changes.
- Reject incomplete generated topic phrases before they reach the site.
- Load publication data with a release-versioned URL so refreshed pages bypass
  cached copies of an older graph.
- Refresh the pinned Python and GitHub Actions dependencies.

## [0.2.3] - 2026-09-20

### Improved

- Replace the favicon with a bold charcoal C on a diagonal mauve-to-peach
  gradient, matching the publication map palette.
- Use the icon on the homepage, 404 page, and map download gallery, with
  versioned URLs so new releases refresh the cached favicon.

## [0.2.2] - 2026-09-20

### Improved

- Give the publication search field and selected List/Map control a muted
  mauve-to-peach gradient, with readable dark text and a matching focus ring.

## [0.2.1] - 2026-09-20

### Improved

- Show the search toolbar in the blurred List background while keeping the
  preview inert and hidden from assistive technology.
- Remove the dot between the site version and update date in the shared footer
  and map download gallery.

## [0.2.0] - 2026-09-20

### Added

- Automatically compile publication maps for LinkedIn profile banners, landscape,
  square and portrait social posts, and 16:9 and 4:3 slides.
- Include dark and light themes, native and 2× PNGs, and scalable SVGs with
  outlined typography. Each layout preserves every paper and topic, avoids
  overlaps, and uses the live map's year palette and topic labels.
- Publish a [map download gallery](https://cmccomb.com/assets/maps/) and ZIP bundle
  on each deployment; attach that deployment's bundle to each new GitHub Release.
- Record snapshot provenance, dimensions, and checksums alongside the exports,
  with automated geometry, bundle, and gallery accessibility checks.

## [0.1.1] - 2026-09-20

### Maintenance

- Update Playwright to 1.63.0 and axe-core's Playwright integration to 4.13.0.
- Update NumPy to 2.5.2 and setuptools to 84.0.0.
- Move Python tooling to 3.12, satisfying NumPy's minimum version, and use one
  `.python-version` file for CI, publication refreshes, and release publishing.

## [0.1.0] - 2026-09-20

First release using three-part site versioning. This establishes the current
site as the baseline and includes the recent publication-browser improvements.

### Added

- Searchable publication List and Map views with shareable search and paper URLs.
- Publication details, source links, citation copying, and keyboard navigation.
- Development, architecture, publication-data, and maintenance guides, plus
  contribution instructions and a pull request template.
- An `llms.txt` guide to the bio, CV, and structured publication data.
- Site version and last-updated date in the footer, with GitHub Releases
  created after successful deployment.

### Improved

- Responsive toolbar, map, list, and detail layouts across narrow and short screens.
- Colorful list previews that match the selected view behind the profile.
- Background clipping during resize, CV icon contrast, and quieter footer text.
- Browser accessibility and regression coverage, validated publication snapshots,
  and deployment of the exact revision that passed CI.
