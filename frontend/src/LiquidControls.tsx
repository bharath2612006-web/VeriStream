import React, { type ButtonHTMLAttributes, type AnchorHTMLAttributes } from "react";

export function LiquidButton({
  children,
  className = "",
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button className={`liquid-control ${className}`} {...props}>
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
    <a className={`liquid-control ${className}`} {...props}>
      <span className="liquid-control-content">{children}</span>
    </a>
  );
}

export function LiquidRange(props: React.InputHTMLAttributes<HTMLInputElement>) {
  return (
    <span className="liquid-range">
      <input {...props} type="range" />
    </span>
  );
}
