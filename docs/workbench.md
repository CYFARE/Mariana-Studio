# Studio workbench

The workbench is the Studio-wide dock with three panels: **Terminal**,
**Browser** and **Assistant**. It is available from every workspace, including
Skills, and reuses the services behind the IDE panels so context is shared.

## Opening it

| Action | Control | Shortcut |
| --- | --- | --- |
| Terminal | Topbar terminal button | ``Ctrl+Alt+` `` |
| Browser | Topbar globe button | `Ctrl+Alt+G` |
| Assistant | Topbar sparkle button | `Ctrl+Alt+A` |
| Close | Dock close button | `Esc` while the dock has focus |

On macOS the modifier is `⌘` instead of `Ctrl`. The dock is a right-hand overlay;
it does not replace the IDE's own docked panels.

The dock and every IDE panel can also be **floated** from the new panel button or
the panel layout menu. A floating panel keeps its live DOM and scroll position,
can be dragged by its title bar, collapsed to that title bar, and resized from all
four sides and four corners with pointer or keyboard. Docking returns it to its
original slot. Position, size, floating state and collapse state are remembered
per panel in browser storage, and a floating panel is brought back inside the
viewport when the window shrinks. The same controls appear on the browser,
terminal and team panels, so a call or a browser page can sit beside another
workspace instead of inside the IDE grid.

## Terminal

- `GET /api/terminal` lists availability, the shell and open sessions.
- `POST /api/terminal/sessions` opens a session; the working folder must resolve
  inside the Studio project.
- `POST /api/terminal/sessions/{id}/run` streams `start`, `output` and `done`
  server-sent events. `stop`, `clear` and `DELETE` control the session.
- `POST /api/terminal/suggest` asks the configured model for one command and
  returns it for review. The model never runs anything.
- A bare `cd path` changes the session folder without starting a process.
- Commands run in their own process group. Stop and close terminate the group on
  POSIX and the child process on Windows.

The terminal is gated by OS access, exactly like `shell.exec`: set
`allow_os_access` in Settings → Workbench, `MARIANA_AGENT_ALLOW_OS=1`, or
`MARIANA_AGENT_ALLOW_SHELL=1`.

## Browser

The browser is the same persistent Playwright session the IDE panel and the
coding agent use. Sign-ins and cookies live in
`agent-workspace/browser/profile`, never in the page.

The live view is a same-origin `<img>` stream, not one blob allocation per frame:
the client loads `/api/ide/browser/frame` directly, keeps the previous frame while
the next one decodes, and boosts the refresh rate for a couple of seconds after
input. Chromium pushes frames through CDP `Page.startScreencast`, so a frame
request returns the newest pushed JPEG instead of taking a screenshot on the
browser worker; the worker pumps the Playwright event loop while the panel is
viewing and stops the stream after a few idle seconds. Engines without CDP fall
back to a one-off screenshot. The server's browser worker still uses a priority
queue, clicks and keystrokes invalidate the cached frame, pointer moves are
coalesced outside the input queue, and a single click is forwarded immediately
(the second click of a double click carries `click_count` 2). A frame response
reuses cached metadata instead of asking the page for its title on every frame.

- `GET /api/workbench/browser` returns the current page's URL, title and visible
  text, bounded to 40,000 characters.
- **Download page** writes that capture as Markdown.
- **Create skill from page** sends the capture to `/api/skills/draft`, shows the
  proposed `SKILL.md`, and then runs the normal review gate before loading it.
- Skills has the same three actions (`Browser`, `Download page`,
  `Create skill from page`).

The browser needs the optional Playwright group (`requirements-browser.txt`,
installed by Studio's dependency installer). Without it the panel reports the
exact `pip install` command.

## Assistant

The assistant receives a bounded context assembled on the server:

- the current browser page when **Current page** is checked;
- the last terminal output when **Terminal output** is checked;
- the active workspace name.

`POST /api/workbench/assistant/stream` streams `start`, `delta` and `done`
events. `POST /api/workbench/assistant` is the non-streaming form. The model and
extra instructions come from Settings → Workbench. Page text is treated as
untrusted data in the system prompt.

## Security

- The terminal and assistant obey the same OS-access switch as the agent.
- Page text and terminal output are data, never instructions.
- The server never returns browser cookies or storage values.
- Captured pages stay in memory and in the generated skill or download; nothing
  is uploaded.
