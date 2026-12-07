// @ts-check
import { defineConfig } from 'astro/config';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeMathjax from 'rehype-mathjax';

/**
 * Promote single-line `$$...$$` nodes (parsed as `inlineMath` by remark-math)
 * to block `math` (display) nodes, matching Obsidian/MathJax behavior.
 */
function remarkDoubleDollarDisplayMath() {
  return (tree, file) => {
    const src = String(file.value ?? '');
    const isDoubleDollar = (node) => {
      if (node?.type !== 'inlineMath') return false;
      const start = node.position?.start?.offset;
      if (typeof start !== 'number') return false;
      return src.slice(start, start + 2) === '$$';
    };

    const transformChildren = (parent) => {
      if (!Array.isArray(parent?.children)) return;
      const nextChildren = [];

      for (const child of parent.children) {
        if (child.type === 'paragraph' && Array.isArray(child.children) && child.children.some(isDoubleDollar)) {
          let buffer = [];
          const flushBuffer = () => {
            const nonEmpty = buffer.some((n) => !(n.type === 'text' && !n.value.trim()));
            if (nonEmpty) {
              nextChildren.push({ type: 'paragraph', children: buffer });
            }
            buffer = [];
          };

          for (const part of child.children) {
            if (isDoubleDollar(part)) {
              flushBuffer();
              nextChildren.push({
                type: 'math',
                value: part.value,
                data: {
                  hName: 'pre',
                  hChildren: [
                    {
                      type: 'element',
                      tagName: 'code',
                      properties: { className: ['language-math', 'math-display'] },
                      children: [{ type: 'text', value: part.value }],
                    },
                  ],
                },
              });
            } else {
              buffer.push(part);
            }
          }
          flushBuffer();
        } else {
          transformChildren(child);
          nextChildren.push(child);
        }
      }

      parent.children = nextChildren;
    };

    transformChildren(tree);
  };
}

export default defineConfig({
  devToolbar: {
    enabled: false,
  },
  markdown: {
    remarkPlugins: [remarkGfm, remarkMath, remarkDoubleDollarDisplayMath],
    rehypePlugins: [rehypeMathjax],
  },
});
