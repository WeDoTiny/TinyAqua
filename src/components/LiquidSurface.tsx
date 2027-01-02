import React, { useCallback, useState } from 'react';

let pointerRafId = 0;
let pendingPointerTarget: HTMLElement | null = null;
let pendingPointerX = 0;
let pendingPointerY = 0;

/**
 * Updates CSS custom properties (--mx, --my) on hover via rAF throttling so liquid-glass cards
 * render a smooth pointer-tracking refractive highlight with zero layout thrashing or React re-renders.
 */
export function handleLiquidPointerMove(e: React.MouseEvent<HTMLElement>): void {
  pendingPointerTarget = e.currentTarget;
  pendingPointerX = e.clientX;
  pendingPointerY = e.clientY;
  if (pointerRafId !== 0) return;
  pointerRafId = window.requestAnimationFrame(() => {
    pointerRafId = 0;
    const el = pendingPointerTarget;
    if (!el || !el.isConnected) return;
    const rect = el.getBoundingClientRect();
    el.style.setProperty('--mx', `${(pendingPointerX - rect.left).toFixed(0)}px`);
    el.style.setProperty('--my', `${(pendingPointerY - rect.top).toFixed(0)}px`);
  });
}

type RippleItem = { id: number; x: number; y: number };

/**
 * Lightweight interactive water-ripple click feedback hook for liquid-glass HUD containers.
 */
export function useLiquidRipples() {
  const [ripples, setRipples] = useState<RippleItem[]>([]);

  const triggerRipple = useCallback((e: React.MouseEvent<HTMLElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const id = Date.now() + Math.random();
    setRipples((prev) => [...prev.slice(-2), { id, x, y }]);
    window.setTimeout(() => {
      setRipples((prev) => prev.filter((item) => item.id !== id));
    }, 460);
  }, []);

  return { ripples, triggerRipple };
}

export function LiquidRippleOverlay({ ripples }: { ripples: RippleItem[] }) {
  if (ripples.length === 0) return null;
  return (
    <span className="pointer-events-none absolute inset-0 overflow-hidden rounded-[inherit]">
      {ripples.map((r) => (
        <span
          key={r.id}
          className="liquid-ripple-ring"
          style={{ left: `${r.x}px`, top: `${r.y}px` }}
        />
      ))}
    </span>
  );
}
