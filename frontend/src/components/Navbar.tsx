"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

export function Navbar() {
  const pathname = usePathname();
  const linkClass = (href: string) =>
    `rounded-lg px-3.5 py-2 text-sm font-medium transition ${
      pathname === href
        ? "bg-indigo-600 text-white"
        : "text-slate-300 hover:bg-slate-800 hover:text-white"
    }`;

  return (
    <header className="border-b border-slate-800 bg-slate-950/80 backdrop-blur">
      <div className="mx-auto flex max-w-5xl items-center justify-between px-4 py-3.5">
        <Link href="/" className="flex items-center gap-2.5 text-base font-semibold tracking-tight text-white">
          <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600/20 text-indigo-400">
            VP
          </span>
          VoicePrint Studio
        </Link>
        <nav className="flex items-center gap-2">
          <Link href="/" className={linkClass("/")}>
            Analyze
          </Link>
          <Link href="/enroll" className={linkClass("/enroll")}>
            Enroll Speakers
          </Link>
        </nav>
      </div>
    </header>
  );
}
