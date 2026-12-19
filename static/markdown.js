/*
 * static/markdown.js
 *
 * Small, dependency-free Markdown renderer for agent answers.
 * Supports headings, paragraphs, bold/italic, inline code, fenced code,
 * bullet and numbered lists, tables, blockquotes, rules and links.
 * Everything is HTML-escaped first, and links are limited to http(s) and
 * site-relative URLs, so model output can never inject markup or scripts.
 */
(function (global) {
  "use strict";

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function safeUrl(url) {
    var u = url.trim();
    if (/^https?:\/\//i.test(u) || /^\/(?!\/)/.test(u)) return u;
    return null;
  }

  // Inline formatting on raw text. Code spans are cut out first so their
  // content is never formatted.
  function inline(text) {
    var codes = [];
    var out = String(text).replace(/`([^`\n]+)`/g, function (_, code) {
      codes.push("<code>" + escapeHtml(code) + "</code>");
      return "\u0000" + (codes.length - 1) + "\u0000";
    });
    out = escapeHtml(out);
    // [text](url)
    out = out.replace(/\[([^\]\n]+)\]\(([^)\s]+)\)/g, function (m, label, url) {
      var href = safeUrl(url.replace(/&amp;/g, "&"));
      return href ? '<a href="' + escapeHtml(href) + '" target="_blank" rel="noopener noreferrer">' + label + "</a>" : m;
    });
    out = out.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/__([^_\n]+)__/g, "<strong>$1</strong>");
    out = out.replace(/(^|[^\w*])\*([^*\n]+)\*(?!\w)/g, "$1<em>$2</em>");
    out = out.replace(/(^|[^\w])_([^_\n]+)_(?!\w)/g, "$1<em>$2</em>");
    return out.replace(/\u0000(\d+)\u0000/g, function (_, i) { return codes[+i]; });
  }

  var RE = {
    fence: /^\s*(```|~~~)\s*([\w+#.-]*)\s*$/,
    heading: /^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$/,
    hr: /^\s{0,3}([-*_])(\s*\1){2,}\s*$/,
    quote: /^\s{0,3}>\s?/,
    bullet: /^(\s*)([-*+])\s+(.*)$/,
    ordered: /^(\s*)(\d{1,9})[.)]\s+(.*)$/,
    tableSep: /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/,
    blank: /^\s*$/
  };

  function splitRow(line) {
    var t = line.trim();
    if (t.charAt(0) === "|") t = t.slice(1);
    if (t.charAt(t.length - 1) === "|") t = t.slice(0, -1);
    return t.split("|").map(function (c) { return c.trim(); });
  }

  function isNumeric(cell) {
    return /^[-+]?[$€£₹]?\s?[\d,]*\.?\d+\s?%?$/.test(cell.trim());
  }

  function codeBlock(code, lang) {
    return '<div class="code"><div class="code-head"><span>' + escapeHtml(lang || "output") +
      '</span><button class="btn btn-ghost btn-sm copy-code" type="button">Copy</button></div>' +
      "<pre><code>" + escapeHtml(code) + "</code></pre></div>";
  }

  function startsBlock(line, next) {
    return RE.fence.test(line) || RE.heading.test(line) || RE.hr.test(line) || RE.quote.test(line) ||
      RE.bullet.test(line) || RE.ordered.test(line) ||
      (line.indexOf("|") !== -1 && next !== undefined && RE.tableSep.test(next));
  }

  function render(src) {
    var lines = String(src || "").replace(/\r\n?/g, "\n").split("\n");
    var html = "";
    var i = 0;

    while (i < lines.length) {
      var line = lines[i];
      var m;

      if (RE.blank.test(line)) { i++; continue; }

      // Fenced code
      if ((m = line.match(RE.fence))) {
        var fenceMark = m[1], lang = m[2], buf = [];
        i++;
        while (i < lines.length && lines[i].trim().indexOf(fenceMark) !== 0) buf.push(lines[i++]);
        i++; // closing fence (or end of text)
        html += codeBlock(buf.join("\n"), lang);
        continue;
      }

      // Heading — shifted down so answers never shout (# → h3)
      if ((m = line.match(RE.heading))) {
        var level = Math.min(6, m[1].length + 2);
        html += "<h" + level + ">" + inline(m[2]) + "</h" + level + ">";
        i++;
        continue;
      }

      if (RE.hr.test(line)) { html += "<hr>"; i++; continue; }

      // Table
      if (line.indexOf("|") !== -1 && i + 1 < lines.length && RE.tableSep.test(lines[i + 1])) {
        var head = splitRow(line);
        var aligns = splitRow(lines[i + 1]).map(function (c) {
          var l = c.charAt(0) === ":", r = c.charAt(c.length - 1) === ":";
          return l && r ? ' class="al-center"' : r ? ' class="al-right"' : "";
        });
        i += 2;
        var rows = [];
        while (i < lines.length && lines[i].indexOf("|") !== -1 && !RE.blank.test(lines[i])) {
          rows.push(splitRow(lines[i++]));
        }
        html += '<div class="table-wrap"><table><thead><tr>' +
          head.map(function (h, c) { return "<th" + (aligns[c] || "") + ">" + inline(h) + "</th>"; }).join("") +
          "</tr></thead><tbody>" +
          rows.map(function (r) {
            return "<tr>" + head.map(function (_, c) {
              var cell = r[c] || "";
              var cls = (aligns[c] ? aligns[c].slice(8, -1) : "") + (isNumeric(cell) ? " num" : "");
              return "<td" + (cls.trim() ? ' class="' + cls.trim() + '"' : "") + ">" + inline(cell) + "</td>";
            }).join("") + "</tr>";
          }).join("") +
          "</tbody></table></div>";
        continue;
      }

      // Blockquote
      if (RE.quote.test(line)) {
        var q = [];
        while (i < lines.length && RE.quote.test(lines[i])) q.push(lines[i++].replace(RE.quote, ""));
        html += "<blockquote>" + render(q.join("\n")) + "</blockquote>";
        continue;
      }

      // Lists (one level; indented sub-items are rendered as nested lists)
      if (RE.bullet.test(line) || RE.ordered.test(line)) {
        html += renderList(lines, i, function (next) { i = next; });
        continue;
      }

      // Paragraph
      var para = [line.trim()];
      i++;
      while (i < lines.length && !RE.blank.test(lines[i]) && !startsBlock(lines[i], lines[i + 1])) {
        para.push(lines[i++].trim());
      }
      html += "<p>" + para.map(inline).join("<br>") + "</p>";
    }
    return html;
  }

  function renderList(lines, start, setNext) {
    var first = lines[start].match(RE.bullet) || lines[start].match(RE.ordered);
    var baseIndent = first[1].length;
    var ordered = RE.ordered.test(lines[start]) && !RE.bullet.test(lines[start]);
    var startNum = ordered ? parseInt(first[2], 10) : 1;
    var items = [];
    var i = start;

    while (i < lines.length) {
      var line = lines[i];
      var m = line.match(RE.bullet) || line.match(RE.ordered);
      if (m && m[1].length <= baseIndent + 1) {
        if (RE.ordered.test(line) !== ordered) break; // bullets ↔ numbers start a new list
        items.push({ text: m[3], children: [] });
        i++;
        continue;
      }
      if (RE.blank.test(line)) {
        // a blank line ends the list unless another item follows
        var n = lines[i + 1];
        var nm = n !== undefined && (n.match(RE.bullet) || n.match(RE.ordered));
        if (nm && nm[1].length <= baseIndent + 1 && RE.ordered.test(n) === ordered) { i++; continue; }
        break;
      }
      if (items.length && /^\s+/.test(line)) {
        items[items.length - 1].children.push(line);
        i++;
        continue;
      }
      break;
    }
    setNext(i);

    var tag = ordered ? "ol" : "ul";
    var open = ordered && startNum !== 1 ? '<ol start="' + startNum + '">' : "<" + tag + ">";
    return open + items.map(function (it) {
      var child = "";
      if (it.children.length) {
        var nested = it.children.join("\n");
        var dedented = nested.replace(new RegExp("^\\s{1," + (baseIndent + 4) + "}", "gm"), "");
        child = (RE.bullet.test(dedented.split("\n")[0]) || RE.ordered.test(dedented.split("\n")[0]))
          ? render(dedented)
          : "<br>" + it.children.map(function (c) { return inline(c.trim()); }).join("<br>");
      }
      return "<li>" + inline(it.text) + child + "</li>";
    }).join("") + "</" + tag + ">";
  }

  global.Markdown = { render: render, escapeHtml: escapeHtml };
})(window);
