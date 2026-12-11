# Themes

Studio ships clean palettes rather than a single tinted default. Every theme
sets surfaces, borders, ink, accents, editor chrome, syntax colours and chart
series together; components must only reference the custom properties in
`mariana/studio/web/css/tokens.css`.

## Available themes

| Mode | Character |
| --- | --- |
| System | Follows the desktop light/dark preference. |
| Light | Neutral grey surfaces with a blue accent (the original Studio light palette). |
| Dark | One Dark surfaces and syntax. |
| Paper | Warm cream surfaces with a deep teal accent. |
| Forest | Sage surfaces with a muted green accent. |
| Rose | Warm blush surfaces with a plum accent. |
| Midnight | Deep navy surfaces with a bright blue accent and the One Dark syntax family. |

The theme menu is on the topbar (the sun/moon button) and in **Models →
Runtimes & settings → Appearance**. The choice is stored in local storage under
`theme` and is applied by `js/theme.js` before first paint, so a reload never
flashes the wrong palette.

## Adding a theme

1. Add the mode to the `supported` list in `js/theme.js` and to the `modes`
   list in `js/boot.js` (label and icon).
2. Add a `:root[data-theme="<name>"]` block to `css/tokens.css`. A light theme
   can override the surface, ink, accent, editor and chart tokens and inherit
   the contrast-safe light syntax colours. A dark theme must set
   `color-scheme: dark` and should override every dark-sensitive token.
3. Check contrast for body text, muted text, focus rings and syntax on both
   `--panel` and `--panel-soft`. Body text is never below 12px.
4. Run `tests/test_studio_assets.py` (it executes `theme.js` under Node) and
   `node --check` on the changed scripts.

No component CSS may add a raw hex value; themes are the only place colours are
defined.
