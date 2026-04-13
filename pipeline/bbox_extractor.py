"""
HTML bounding-box extractor using Playwright.

Renders an HTML string in a headless Chromium browser, queries every visible
DOM element, and returns a list of bounding boxes with semantic labels.
"""

import io
from collections import Counter

from playwright.sync_api import sync_playwright
from PIL import Image, ImageDraw, ImageFont


class HTMLBoundingBoxExtractor:
    DEFAULT_VIEWPORT_WIDTH = 1200
    DEFAULT_VIEWPORT_HEIGHT = 800
    DEFAULT_RENDER_TIMEOUT = 5000

    _GET_ELEMENT_DATA_JS = """
    el => {
        const tagName = el.tagName.toLowerCase();

        // 1. NOISE REDUCTION: Ignore internal SVG paths
        const svgInternals = new Set(['path', 'rect', 'circle', 'polygon', 'ellipse', 'g', 'defs', 'stop', 'line', 'polyline']);
        if (svgInternals.has(tagName)) return null;

        // 2. VISIBILITY & OCCLUSION CHECK
        const style = window.getComputedStyle(el);

        // A. Basic CSS Visibility
        const isCssVisible = style.display !== 'none' &&
                            style.visibility !== 'hidden' &&
                            style.opacity !== '0' &&
                            el.offsetParent !== null;

        if (!isCssVisible) return { 'is_visible': false };

        // B. Geometric Validity
        const rect = el.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return { 'is_visible': false };

        // C. VIEWPORT INTERSECTION CHECK
        const viewportWidth = window.innerWidth;
        const viewportHeight = window.innerHeight;

        const visibleLeft = Math.max(0, rect.left);
        const visibleTop = Math.max(0, rect.top);
        const visibleRight = Math.min(viewportWidth, rect.right);
        const visibleBottom = Math.min(viewportHeight, rect.bottom);

        const visibleWidth = visibleRight - visibleLeft;
        const visibleHeight = visibleBottom - visibleTop;

        if (visibleWidth <= 0 || visibleHeight <= 0) {
            return { 'is_visible': false };
        }

        const visibleArea = visibleWidth * visibleHeight;
        const totalArea = rect.width * rect.height;
        const visibleRatio = visibleArea / totalArea;

        const MIN_VISIBLE_RATIO = 0.1;
        const MIN_VISIBLE_AREA = 100;

        if (visibleRatio < MIN_VISIBLE_RATIO && visibleArea < MIN_VISIBLE_AREA) {
            return { 'is_visible': false };
        }

        // D. SCROLLABLE ANCESTOR CLIP CHECK
        let ancestor = el.parentElement;
        while (ancestor && ancestor !== document.body && ancestor !== document.documentElement) {
            const ancestorStyle = window.getComputedStyle(ancestor);
            const overflow = ancestorStyle.overflow + ancestorStyle.overflowX + ancestorStyle.overflowY;

            if (overflow.includes('hidden') || overflow.includes('scroll') || overflow.includes('auto')) {
                const ancestorRect = ancestor.getBoundingClientRect();

                const clippedLeft = Math.max(visibleLeft, ancestorRect.left);
                const clippedTop = Math.max(visibleTop, ancestorRect.top);
                const clippedRight = Math.min(visibleRight, ancestorRect.right);
                const clippedBottom = Math.min(visibleBottom, ancestorRect.bottom);

                if (clippedRight <= clippedLeft || clippedBottom <= clippedTop) {
                    return { 'is_visible': false };
                }

                const clippedArea = (clippedRight - clippedLeft) * (clippedBottom - clippedTop);
                if (clippedArea < MIN_VISIBLE_AREA && (clippedArea / totalArea) < MIN_VISIBLE_RATIO) {
                    return { 'is_visible': false };
                }
            }
            ancestor = ancestor.parentElement;
        }

        // E. OCCLUSION CHECK (Multi-point sampling)
        const samplePoints = [
            { x: rect.left + rect.width * 0.5, y: rect.top + rect.height * 0.5 },
            { x: rect.left + rect.width * 0.25, y: rect.top + rect.height * 0.25 },
            { x: rect.left + rect.width * 0.75, y: rect.top + rect.height * 0.25 },
            { x: rect.left + rect.width * 0.25, y: rect.top + rect.height * 0.75 },
            { x: rect.left + rect.width * 0.75, y: rect.top + rect.height * 0.75 },
        ];

        let visiblePoints = 0;
        for (const point of samplePoints) {
            if (point.x >= 0 && point.y >= 0 &&
                point.x <= viewportWidth && point.y <= viewportHeight) {
                const topEl = document.elementFromPoint(point.x, point.y);
                if (topEl) {
                    const isVisible = topEl === el || el.contains(topEl) || topEl.contains(el);
                    if (isVisible) visiblePoints++;
                }
            }
        }

        if (visiblePoints === 0) {
            return { 'is_visible': false };
        }

        // 3. PREPARE DATA - Use TIGHT bounding box when possible
        // For elements whose layout box is much wider than their actual content
        // (e.g. block elements in flex/grid layouts), walk individual text nodes
        // and inline replaced content to compute precise rendered bounds.
        let tightRect = rect;

        // Check if element has meaningful visual container styling
        // (background, border, box-shadow) — if so, the full layout box IS
        // the visual boundary and should not be shrunk.
        const _bg = style.backgroundColor;
        const hasBg = _bg && _bg !== 'rgba(0, 0, 0, 0)' && _bg !== 'transparent';
        const hasBorder = style.borderStyle !== 'none' && parseFloat(style.borderWidth) > 0;
        const hasShadow = style.boxShadow && style.boxShadow !== 'none';
        const hasVisualBox = hasBg || hasBorder || hasShadow;

        // Tags eligible for tight-boxing: text-bearing elements + generic
        // containers that often hold text.  Interactive elements with their own
        // visual affordance (buttons, inputs) are excluded.
        const _tightTags = new Set([
            'a', 'label', 'span', 'b', 'i', 'em', 'strong', 'code', 'small',
            'abbr', 'li', 'td', 'th', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
            'p', 'div', 'section', 'article', 'dd', 'dt', 'figcaption',
            'blockquote', 'cite', 'address', 'time', 'mark', 'q'
        ]);
        const _noTighten = new Set(['button', 'input', 'select', 'textarea', 'img', 'svg', 'video', 'canvas', 'iframe']);

        const shouldTighten = _tightTags.has(tagName) && !hasVisualBox && !_noTighten.has(tagName);

        if (shouldTighten) {
            try {
                let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;

                // Walk every text node; collect its per-line rendered rects.
                const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT, null);
                const range = document.createRange();
                let tn;
                while (tn = walker.nextNode()) {
                    if (!tn.textContent.trim()) continue;
                    range.selectNode(tn);
                    const rects = range.getClientRects();
                    for (const r of rects) {
                        if (r.width > 0 && r.height > 0) {
                            minX = Math.min(minX, r.x);
                            minY = Math.min(minY, r.y);
                            maxX = Math.max(maxX, r.x + r.width);
                            maxY = Math.max(maxY, r.y + r.height);
                        }
                    }
                }

                // Also include inline replaced content (images, icons, SVGs)
                // so the box wraps everything the user "sees" in this element.
                const inlineContent = el.querySelectorAll('img, svg, i, [class*="icon"]');
                for (const child of inlineContent) {
                    const cr = child.getBoundingClientRect();
                    if (cr.width > 0 && cr.height > 0) {
                        minX = Math.min(minX, cr.x);
                        minY = Math.min(minY, cr.y);
                        maxX = Math.max(maxX, cr.x + cr.width);
                        maxY = Math.max(maxY, cr.y + cr.height);
                    }
                }

                if (minX < Infinity && maxX > minX && maxY > minY) {
                    const tW = maxX - minX;
                    const tH = maxY - minY;
                    const tArea = tW * tH;
                    const eArea = rect.width * rect.height;

                    // Use tight bounds when meaningfully smaller (>5% reduction).
                    // A small 2px padding prevents overly snug boxes.
                    if (tArea < eArea * 0.95) {
                        const PAD = 2;
                        tightRect = {
                            x:      minX - PAD,
                            y:      minY - PAD,
                            width:  tW + PAD * 2,
                            height: tH + PAD * 2,
                            right:  maxX + PAD,
                            bottom: maxY + PAD
                        };
                    }
                }
            } catch (e) {}
        }

        const bbox = {
            'x': Math.max(0, tightRect.x),
            'y': Math.max(0, tightRect.y),
            'width': Math.min(tightRect.right, viewportWidth) - Math.max(0, tightRect.x),
            'height': Math.min(tightRect.bottom, viewportHeight) - Math.max(0, tightRect.y)
        };

        if (bbox.width <= 0 || bbox.height <= 0) {
            return { 'is_visible': false };
        }

        // 4. EXTRACT TEXT
        let textContent = '';
        try {
            if (tagName === 'input') {
                const inputType = (el.type || 'text').toLowerCase();
                if (['text', 'email', 'password', 'search', 'url'].includes(inputType)) {
                    textContent = el.value || el.placeholder || '';
                } else if (['button', 'submit', 'reset'].includes(inputType)) {
                    textContent = el.value || el.textContent || '';
                } else {
                    textContent = el.value || el.name || '';
                }
            } else if (tagName === 'select') {
                const selected = el.selectedOptions[0];
                textContent = selected ? selected.textContent : el.name || '';
            } else if (tagName === 'textarea') {
                textContent = el.value || el.placeholder || '';
            } else if (tagName === 'img') {
                textContent = el.alt || el.title || el.src.split('/').pop() || 'image';
            } else if (tagName === 'button') {
                textContent = el.textContent || el.value || el.title || '';
            } else if (tagName === 'a') {
                textContent = el.textContent || el.title || el.href.split('/').pop() || '';
            } else if (tagName === 'svg') {
                const svgTitle = el.querySelector('title');
                if (svgTitle && svgTitle.textContent.trim()) {
                    textContent = svgTitle.textContent.trim();
                } else {
                    textContent = el.getAttribute('aria-label') || el.getAttribute('title') || '';
                }
                if (!textContent && el.parentElement) {
                    const p = el.parentElement;
                    textContent = p.getAttribute('aria-label') || p.getAttribute('title')
                               || p.getAttribute('data-tooltip') || p.getAttribute('data-title') || '';
                }
            } else {
                let directText = '';
                for (let node of el.childNodes) {
                    if (node.nodeType === Node.TEXT_NODE) {
                        directText += node.textContent;
                    }
                }
                if (!directText.trim()) {
                    directText = el.textContent || el.innerText || '';
                }
                textContent = directText.trim();
            }
            if (!textContent) {
                textContent = el.getAttribute('aria-label') || el.getAttribute('title')
                           || el.getAttribute('data-tooltip') || el.getAttribute('data-title') || '';
            }
        } catch {}

        // 5. PARENT CONTEXT DISCOVERY
        const _semanticTags = new Set(['form','nav','header','footer','main','section','dialog','aside','ul','ol']);
        const _semanticRoles = new Set(['dialog','navigation','search','banner','main','complementary','listbox','list','menu','menubar','toolbar','tablist']);
        let parentContext = '';
        let curr = el.parentElement;
        let depth = 0;
        while (curr && curr !== document.body && curr !== document.documentElement && depth < 10) {
            const pId = curr.getAttribute('id');
            if (pId) { parentContext = pId; break; }
            const pTag = curr.tagName.toLowerCase();
            const pRole = curr.getAttribute('role') || '';
            if (_semanticTags.has(pTag) || _semanticRoles.has(pRole)) {
                parentContext = curr.getAttribute('aria-label') || pTag;
                break;
            }
            curr = curr.parentElement;
            depth++;
        }
        if (!parentContext && el.parentElement) {
            const pClass = (el.parentElement.getAttribute('class') || '').trim().split(/\\s+/)[0];
            if (pClass && pClass.length > 1) parentContext = '.' + pClass;
        }

        // 6. EXTRACT CONTEXT
        let context = [];
        try {
            if (el.form && (el.form.name || el.form.id)) context.push(`form: ${el.form.name || el.form.id}`);
            if (tagName === 'input' && el.type && el.type !== 'text') context.push(`type: ${el.type}`);
            if (tagName === 'a' && el.href) context.push(`href: ${el.href.substring(0, 50)}`);
            if (el.hasAttribute('role')) context.push(`role: ${el.getAttribute('role')}`);
            if (el.hasAttribute('aria-label')) {
                const ariaLabel = el.getAttribute('aria-label');
                if (ariaLabel && ariaLabel !== textContent) context.push(`aria: "${ariaLabel}"`);
            }
            if (el.disabled) context.push('disabled');
            if (el.required) context.push('required');
        } catch {}

        // 7. HTML SNIPPET
        let htmlSnippet = '';
        try {
            htmlSnippet = el.outerHTML.replace(/\\s+/g, ' ').trim();
            if (htmlSnippet.length > 800) htmlSnippet = htmlSnippet.slice(0, 797) + '...';
        } catch {}

        return {
            'is_visible': true,
            'bbox': bbox,
            'tag_name': tagName,
            'id': el.getAttribute('id') || '',
            'class': el.getAttribute('class') || '',
            'text_content': textContent,
            'context_info': context.join(', '),
            'parent_context': parentContext,
            'html_snippet': htmlSnippet,
            'is_interactive': (tagName === 'a' || tagName === 'button' || tagName === 'input' || tagName === 'select' || tagName === 'textarea' || el.onclick != null || style.cursor === 'pointer')
        };
    }
    """

    def __init__(self, viewport_width=None, viewport_height=None):
        self.viewport_width = viewport_width or self.DEFAULT_VIEWPORT_WIDTH
        self.viewport_height = viewport_height or self.DEFAULT_VIEWPORT_HEIGHT
        self.image_width = self.viewport_width
        self.image_height = self.viewport_height
        self.absolute_coords = False
        self.playwright = None
        self.browser = None
        self.page = None
        self.last_html_content = None

    def __enter__(self):
        self.playwright = sync_playwright().start()
        self.browser = self.playwright.chromium.launch(headless=True)
        self.page = self.browser.new_page(
            viewport={"width": self.viewport_width, "height": self.viewport_height}
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.page:
            self.page.close()
        if self.browser:
            self.browser.close()
        if self.playwright:
            self.playwright.stop()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, html_content, image_width, image_height,
                absolute_coords=False, only_leaf_boxes=False):
        """Extract bounding boxes for all visible elements in the rendered HTML."""
        if not html_content or not html_content.strip():
            return []
        self.image_width = image_width
        self.image_height = image_height
        self.absolute_coords = absolute_coords

        try:
            self._load_page_content(html_content)
            elements = self.page.query_selector_all(
                "body *:not(script):not(style):not(noscript)"
            )

            processed_boxes = []
            for element in elements:
                try:
                    data = self._extract_element_bbox(element)
                    if data:
                        processed_boxes.append(data)
                except Exception:
                    continue

            final_boxes = self._filter_spatially_redundant_boxes(processed_boxes)

            if only_leaf_boxes:
                final_boxes = self._filter_parent_boxes(final_boxes)

            final_boxes = self._make_labels_unique(final_boxes)
            return final_boxes

        except Exception as e:
            print(f"Error during extraction: {e}")
            return []

    def visualize(self, html_content, bounding_boxes=None, output_path=None,
                  only_leaf_boxes=False):
        """Render the page and overlay bounding boxes on the screenshot."""
        try:
            self._load_page_content(html_content)
            if bounding_boxes is None:
                bounding_boxes = self.extract(
                    html_content, self.image_width, self.image_height,
                    only_leaf_boxes=only_leaf_boxes,
                )

            screenshot = self.page.screenshot()
            image = Image.open(io.BytesIO(screenshot))
            draw = ImageDraw.Draw(image)
            font = self._load_font()
            colors = ["red", "blue", "green", "yellow", "purple", "orange", "cyan"]

            for i, bbox in enumerate(bounding_boxes):
                color = colors[i % len(colors)]
                if self.absolute_coords:
                    xc, yc = bbox["x_center"], bbox["y_center"]
                    w, h = bbox["width"], bbox["height"]
                else:
                    xc = bbox["x_center"] * self.image_width / 100
                    yc = bbox["y_center"] * self.image_height / 100
                    w = bbox["width"] * self.image_width / 100
                    h = bbox["height"] * self.image_height / 100

                x1, y1 = xc - w / 2, yc - h / 2
                x2, y2 = xc + w / 2, yc + h / 2

                draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

                center_size = 2
                draw.ellipse(
                    [xc - center_size, yc - center_size, xc + center_size, yc + center_size],
                    fill=color,
                )

                label = str(i)
                label_x = x1
                label_y = max(0, y1 - 15)

                if font:
                    left, top, right, bottom = draw.textbbox((label_x, label_y), label, font=font)
                    draw.rectangle((left - 2, top - 2, right + 2, bottom + 2), fill=color)
                    draw.text((label_x, label_y), label, fill="white", font=font)
                else:
                    draw.text((label_x, label_y), label, fill=color)

            if output_path:
                image.save(output_path)
                print(f"Visualization saved to {output_path}")
            return image

        except Exception as e:
            print(f"Visualization error: {e}")
            return None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_page_content(self, html_content):
        if html_content == self.last_html_content and self.page:
            return
        if not self.page:
            raise RuntimeError("Browser is not running.")
        try:
            self.page.set_content(html_content)
            self.page.wait_for_load_state("domcontentloaded", timeout=5000)
            self.page.wait_for_timeout(self.DEFAULT_RENDER_TIMEOUT)
            self.last_html_content = html_content
        except Exception as e:
            print(f"Warning: Error setting HTML content: {e}")
            self.last_html_content = None
            raise

    def _extract_element_bbox(self, element):
        try:
            element_data = element.evaluate(self._GET_ELEMENT_DATA_JS)
            if not element_data or not element_data.get("is_visible"):
                return None

            bbox = element_data.get("bbox")
            if not self._visible_in_viewport(bbox):
                return None

            element_data["text_content"] = self._clean_text_content(
                element_data.get("text_content", "")
            )
            label = self._create_element_label(element_data)
            coordinates = self._normalize_coordinates(bbox)

            return {
                "label": label,
                "html_snippet": element_data.get("html_snippet", ""),
                "is_interactive": element_data.get("is_interactive", False),
                **coordinates,
            }
        except Exception:
            return None

    # ------------------------------------------------------------------
    # De-duplication
    # ------------------------------------------------------------------

    def _filter_spatially_redundant_boxes(self, boxes):
        if not boxes:
            return []
        boxes.sort(key=lambda x: x["width"] * x["height"])

        unique = []
        for current in boxes:
            is_redundant = False
            curr_rect = (current["x_center"], current["y_center"],
                         current["width"], current["height"])

            for kept in unique:
                kept_rect = (kept["x_center"], kept["y_center"],
                             kept["width"], kept["height"])
                if self._is_nearly_identical(curr_rect, kept_rect):
                    if self._calculate_importance(current) > self._calculate_importance(kept):
                        unique.remove(kept)
                        unique.append(current)
                    is_redundant = True
                    break

            if not is_redundant:
                unique.append(current)

        for b in unique:
            b.pop("is_interactive", None)
        return unique

    @staticmethod
    def _is_nearly_identical(r1, r2, tol=2.0):
        return all(abs(r1[i] - r2[i]) < tol for i in range(4))

    @staticmethod
    def _calculate_importance(item):
        score = 0
        tag = item["label"].split()[0].lower()
        if item.get("is_interactive"):
            score += 50
        if "button" in tag or "input" in tag or "link" in tag:
            score += 30
        if "container" in tag:
            score -= 10
        return score

    def _filter_parent_boxes(self, boxes):
        """Keep only leaf boxes (those that don't contain any other box)."""
        if not boxes:
            return []
        leaf_boxes = []
        for i, box_i in enumerate(boxes):
            is_parent = False
            for j, box_j in enumerate(boxes):
                if i != j and self._box_contains_box(box_i, box_j):
                    is_parent = True
                    break
            if not is_parent:
                leaf_boxes.append(box_i)
        return leaf_boxes

    def _box_contains_box(self, parent, child):
        """Check if parent box completely contains child box."""
        p_x1 = parent["x_center"] - parent["width"] / 2
        p_y1 = parent["y_center"] - parent["height"] / 2
        p_x2 = parent["x_center"] + parent["width"] / 2
        p_y2 = parent["y_center"] + parent["height"] / 2

        c_x1 = child["x_center"] - child["width"] / 2
        c_y1 = child["y_center"] - child["height"] / 2
        c_x2 = child["x_center"] + child["width"] / 2
        c_y2 = child["y_center"] + child["height"] / 2

        tolerance = 0.5
        return (
            p_x1 <= c_x1 + tolerance
            and p_y1 <= c_y1 + tolerance
            and p_x2 >= c_x2 - tolerance
            and p_y2 >= c_y2 - tolerance
            and not (
                abs(p_x1 - c_x1) < tolerance
                and abs(p_y1 - c_y1) < tolerance
                and abs(p_x2 - c_x2) < tolerance
                and abs(p_y2 - c_y2) < tolerance
            )
        )

    def _make_labels_unique(self, boxes):
        """Guarantee every label in the output list is unique."""
        if not boxes:
            return boxes

        boxes = sorted(boxes, key=lambda b: (b["y_center"], b["x_center"]))
        label_counts = Counter(b["label"] for b in boxes)

        label_seen = {}
        result = []
        for b in boxes:
            label = b["label"]
            if label_counts[label] > 1:
                n = label_seen.get(label, 0) + 1
                label_seen[label] = n
                if n > 1:
                    b = dict(b)
                    b["label"] = f"{label} #{n}"
            result.append(b)
        return result

    # ------------------------------------------------------------------
    # Naming logic
    # ------------------------------------------------------------------

    def _create_element_label(self, element_data):
        try:
            parts = []
            tag_name = element_data.get("tag_name", "unknown")
            element_class = element_data.get("class", "")

            semantic_role = self._get_semantic_role(tag_name, element_class)
            if semantic_role:
                parts.append(semantic_role)
            if element_data.get("id"):
                parts.append(f"'{element_data['id']}'")
            if element_class:
                primary_class = element_class.split()[0]
                if primary_class and len(primary_class) > 1:
                    parts.append(f"'.{primary_class}'")
            if element_data.get("text_content"):
                parts.append(f"'{element_data['text_content']}'")
            if element_data.get("context_info"):
                parts.append(f"({element_data['context_info']})")

            parent_context = element_data.get("parent_context", "")
            if parent_context:
                parts.append(f"[in {parent_context}]")

            return " ".join(parts) if parts else f"{tag_name} element"
        except Exception:
            return f"{element_data.get('tag_name', 'unknown')} element"

    def _get_semantic_role(self, tag_name, element_class):
        tag_semantic_map = {
            "button": "Button", "input": "Input", "textarea": "Textarea",
            "select": "Select", "option": "Option", "img": "Image", "a": "Link",
            "nav": "Navigation", "header": "Header", "footer": "Footer",
            "main": "Main Content", "aside": "Sidebar", "article": "Article",
            "section": "Section", "h1": "Heading", "h2": "Heading", "h3": "Heading",
            "h4": "Heading", "h5": "Heading", "h6": "Heading", "p": "Paragraph",
            "ul": "List", "ol": "List", "li": "List Item", "table": "Table",
            "tr": "Table Row", "td": "Cell", "th": "Header Cell", "form": "Form",
            "label": "Label", "summary": "Summary", "details": "Details",
            "dialog": "Dialog", "progress": "Progress Bar", "meter": "Meter",
        }
        if element_class:
            class_roles = self._extract_semantic_from_class(element_class.lower())
            if class_roles:
                return class_roles
        return tag_semantic_map.get(tag_name, self._get_generic_role(tag_name))

    @staticmethod
    def _extract_semantic_from_class(lower_class):
        semantic_patterns = [
            ("menu", "Menu"), ("nav", "Navigation"), ("card", "Card"),
            ("modal", "Modal"), ("dialog", "Dialog"), ("tooltip", "Tooltip"),
            ("dropdown", "Dropdown"), ("popover", "Popover"), ("accordion", "Accordion"),
            ("tab", "Tab"), ("badge", "Badge"), ("alert", "Alert"),
            ("notification", "Notification"), ("banner", "Banner"), ("sidebar", "Sidebar"),
            ("header", "Header"), ("footer", "Footer"), ("btn", "Button"),
            ("button", "Button"), ("link", "Link"), ("clickable", "Clickable"),
            ("icon", "Icon"), ("avatar", "Avatar"), ("thumbnail", "Thumbnail"),
        ]
        for pattern, role in semantic_patterns:
            if pattern in lower_class:
                return role
        return None

    @staticmethod
    def _get_generic_role(tag_name):
        if tag_name in ("div", "span"):
            return "Container"
        return tag_name.title() + " Element"

    @staticmethod
    def _clean_text_content(text_content):
        if not text_content:
            return ""
        text_content = " ".join(text_content.split()).replace("\n", " ").replace("\t", " ")
        if len(text_content) > 50:
            text_content = text_content[:47] + "..."
        return text_content

    def _visible_in_viewport(self, bbox):
        if not bbox:
            return False
        x = bbox.get("x", 0)
        y = bbox.get("y", 0)
        w = bbox.get("width", 0)
        h = bbox.get("height", 0)
        if (x + w) <= 0 or (y + h) <= 0:
            return False
        if x >= self.viewport_width or y >= self.viewport_height:
            return False
        return True

    def _normalize_coordinates(self, bbox):
        if self.absolute_coords:
            return {
                "x_center": int(bbox["x"] + bbox["width"] / 2),
                "y_center": int(bbox["y"] + bbox["height"] / 2),
                "width": int(bbox["width"]),
                "height": int(bbox["height"]),
            }
        return {
            "x_center": round((bbox["x"] + bbox["width"] / 2) / self.image_width * 100, 1),
            "y_center": round((bbox["y"] + bbox["height"] / 2) / self.image_height * 100, 1),
            "width": round(bbox["width"] / self.image_width * 100, 1),
            "height": round(bbox["height"] / self.image_height * 100, 1),
        }

    @staticmethod
    def _load_font():
        try:
            return ImageFont.truetype("arial.ttf", 14)
        except Exception:
            return ImageFont.load_default()
