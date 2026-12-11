import React, { type ButtonHTMLAttributes, type AnchorHTMLAttributes } from "react";
import { GlassLayer } from "./components/liquid-glass/glass-layer";

export function LiquidButton({
  children,
  className = "",
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button data-glass-host="" className={`liquid-control ${className}`} {...props}>
      <GlassLayer material="clear" blur={7} />
      <span className="liquid-control-content">{children}</span>
    </button>
  );
}

export function LiquidLink({
  children,
  className = "",
  ...props
}: AnchorHTMLAttributes<HTMLAnchorElement>) {
  return (
    <a data-glass-host="" className={`liquid-control ${className}`} {...props}>
      <GlassLayer material="clear" blur={7} />
      <span className="liquid-control-content">{children}</span>
    </a>
  );
}

export function LiquidRange(props: React.InputHTMLAttributes<HTMLInputElement>) {
  return (
    <span className="liquid-range" data-glass-host="">
      <GlassLayer material="tinted" blur={3} />
      <input {...props} type="range" />
    </span>
  );
}
