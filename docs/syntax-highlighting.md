# Syntax highlighting

`web/js/highlight.js` is a dependency-free, line-oriented tokenizer. It returns
token ranges for a line and the lexer state for the next line, which lets the
editor checkpoint long files and scan only visible lines.

## Nested languages

The tokenizer composes grammars instead of switching to plain text:

| Container | Nested content |
| --- | --- |
| HTML/XML | `<script>` as JavaScript or TypeScript; `<script type="application/json">`, import maps and speculation rules as JSON; `<script type="text/…html">` as markup; `<style>` as CSS/SCSS |
| HTML attributes | `style="…"` as CSS, `on*`, `@event` and `x-on:` / `v-on:` values as JavaScript |
| JavaScript/TypeScript | template literals as strings with `${…}` expressions, and tagged `` html`…` ``, `` css`…` ``, `` sql`…` ``, `` json`…` ``, `` graphql`…` `` and `` markdown`…` `` templates highlighted by that grammar |
| JSX/TSX | tags, attributes, child text and `{…}` expressions, with JavaScript outside the markup |
| Markdown | fenced code blocks by language, indented code, inline code, and block/inline HTML including nested scripts and styles |

State survives line boundaries for comments, strings, raw HTML elements,
fenced code, template literals and JSX depth. A nested scanner receives the
embedded slice, runs its grammar and shifts token ranges back into the parent
line; the embedded lexer state is stored alongside the parent state.

## Token types

The editor maps these types to `--syntax-*` tokens: `comment`, `keyword`,
`string`, `number`, `function`, `type`, `constant`, `builtin`, `variable`, `tag`,
`attr`, `property`, `operator`, `meta`, `link`, `heading`, `code`, `strong`,
`emphasis`, `strikethrough`, `punctuation`, `added` and `removed`.

## Details

- Template expressions skip nested braces and quoted strings before returning to
  the embedded grammar; a template that continues on the next line resumes where
  it stopped.
- Tagged templates choose the nested grammar from the identifier immediately
  before the opening backtick. Untagged templates stay strings.
- JSX starts only where a tag is legal (after `=`, `(`, `[`, `{`, `,`, `:`, `;`,
  `!`, `&`, `|`, `?`, `return`, `yield`, `case`, `else`, `default`, `await`);
  comparisons such as `a < b` stay JavaScript.
- Lines longer than 20,000 characters are not scanned, keeping the editor
  responsive on minified files.

`tests/test_studio_assets.py` exercises HTML, JSON-in-script, CSS/JS attributes,
tagged templates, JSX and Markdown fences through a Node `vm` harness.
