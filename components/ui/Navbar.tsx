"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Home, Menu, X, PenTool, Languages } from "lucide-react";
import { Button } from "@/components/ui/button";

const navItems = [
  {
    title: "Home",
    href: "/",
    icon: Home,
  },
  {
    title: "Whiteboard",
    href: "/whiteboard",
    icon: PenTool,
  },
  {
    title: "Sign Interpreter",
    href: "/sign-interpreter",
    icon: Languages,
  },
];

export default function Navbar() {
  const pathname = usePathname();
  const [menuOpen, setMenuOpen] = useState(false);

  return (
    <header className="sticky top-0 z-50 border-b border-border/70 bg-background/95 backdrop-blur-xl shadow-sm">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-4 px-6">
        <Link
          href="/"
          className="group inline-flex items-center gap-3 rounded-2xl px-3 py-2 transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
        >
          <span className="inline-flex h-10 w-10 items-center justify-center rounded-2xl bg-gradient-to-br from-primary/90 to-accent/70 text-sm font-bold text-white shadow-lg">
            A
          </span>
          <span className="text-sm font-semibold tracking-tight text-foreground">
            Accessibility AI
          </span>
        </Link>

        <nav className="hidden items-center gap-2 md:flex">
          {navItems.map(({ title, href, icon: Icon }) => {
            const active = pathname === href;

            return (
              <Link
                key={href}
                href={href}
                className={`flex items-center gap-2 rounded-2xl px-4 py-2 text-sm font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${
                  active
                    ? "bg-primary text-primary-foreground shadow-sm"
                    : "text-foreground/85 hover:bg-muted"
                }`}
              >
                <Icon size={18} />
                {title}
              </Link>
            );
          })}
        </nav>

        <Button
          variant="ghost"
          size="icon"
          className="md:hidden"
          aria-label="Open navigation menu"
          onClick={() => setMenuOpen(true)}
        >
          <Menu />
        </Button>
      </div>

      <AnimatePresence>
        {menuOpen ? (
          <motion.div
            initial={{ opacity: 0, y: -10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
            className="md:hidden"
          >
            <div className="space-y-3 border-t border-border/70 bg-background/95 px-6 py-5 backdrop-blur-xl">
              <div className="flex items-center justify-between">
                <p className="text-sm font-semibold uppercase tracking-[0.24em] text-slate-500">
                  Menu
                </p>
                <Button
                  variant="ghost"
                  size="icon"
                  aria-label="Close navigation menu"
                  onClick={() => setMenuOpen(false)}
                >
                  <X />
                </Button>
              </div>
              <div className="space-y-2">
                {navItems.map(({ title, href, icon: Icon }) => {
                  const active = pathname === href;

                  return (
                    <Link
                      key={href}
                      href={href}
                      className={`flex w-full items-center gap-3 rounded-2xl border border-border/70 px-4 py-3 text-sm font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${
                        active
                          ? "bg-primary/10 text-primary"
                          : "text-foreground/90 hover:bg-muted"
                      }`}
                      onClick={() => setMenuOpen(false)}
                    >
                      <Icon size={18} />
                      {title}
                    </Link>
                  );
                })}
              </div>
            </div>
          </motion.div>
        ) : null}
      </AnimatePresence>
    </header>
  );
}
