import { expect, test } from "@playwright/test";

// End to end against a real backend (mlm.server) with an empty data directory.
// Screenshots go to test-results/ so the design can be looked at, not assumed.
test("sign up, tell, ask, refuse, see the trace, forget", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));

  await page.goto("/");
  await expect(page).toHaveURL(/\/login/);
  await page.screenshot({ path: "test-results/01-login.png" });

  await page.getByRole("button", { name: "Create account" }).click();
  await page.getByLabel("Name").fill("Aji");
  await page.getByLabel("Email").fill(`aji${Date.now()}@example.com`);
  await page.getByLabel("Password").fill("correct horse battery");
  await page.locator("form").getByRole("button", { name: "Create account" }).click();

  await expect(page.getByRole("heading", { name: "What's on your mind?" })).toBeVisible({ timeout: 60_000 });
  await page.screenshot({ path: "test-results/02-welcome.png" });

  const box = page.getByRole("textbox");
  await box.fill("my sister tolu is a nurse at uch ibadan");
  await box.press("Enter");
  await expect(page.getByText("Got it. I'll remember that.")).toBeVisible({ timeout: 90_000 });

  await page.getByRole("textbox").fill("i am 23 years old and i work as an engineer");
  await page.getByRole("textbox").press("Enter");
  await expect(page.getByText("Got it. I'll remember that.").nth(1)).toBeVisible({ timeout: 60_000 });

  await page.getByRole("textbox").fill("how old am i");
  await page.getByRole("textbox").press("Enter");
  await expect(page.locator(".msg.assistant").nth(2).locator(".answer")).not.toBeEmpty({ timeout: 60_000 });

  await page.getByRole("textbox").fill("who is the president of france");
  await page.getByRole("textbox").press("Enter");
  await expect(page.getByText("I don't know. That isn't in my memory yet.")).toBeVisible({ timeout: 60_000 });

  await page.getByRole("button", { name: "Confidence and trace" }).last().click();
  await expect(page.locator(".trace").last()).toBeVisible();
  await page.locator(".trace").last().scrollIntoViewIfNeeded();
  await page.waitForTimeout(600);
  await page.screenshot({ path: "test-results/03-chat-trace.png" });
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
  expect(overflow).toBe(false);

  await page.getByRole("button", { name: "Memory" }).first().click();
  await page.waitForTimeout(500);
  await expect(page.getByText("What JimsAI knows about you")).toBeVisible();
  await page.screenshot({ path: "test-results/04-memory.png" });
  await page.getByRole("button", { name: /^Forget: my sister/ }).click();
  await expect(page.getByRole("button", { name: /^Forget: my sister/ })).toHaveCount(0, { timeout: 30_000 });
  await page.keyboard.press("Escape");

  await page.goto("/admin");
  await expect(page.getByRole("heading", { name: "People and roles" })).toBeVisible();
  await page.screenshot({ path: "test-results/05-admin.png", fullPage: true });

  await page.goto("/base");
  await expect(page.getByText("Measured on data it never trained on")).toBeVisible({ timeout: 60_000 });
  await page.screenshot({ path: "test-results/06-base.png", fullPage: true });

  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await page.locator(".threadTitle").first().waitFor({ state: "attached" });
  await page.getByRole("button", { name: "Open sidebar" }).click().catch(() => undefined);
  await page.waitForTimeout(400);
  await page.screenshot({ path: "test-results/07-phone-sidebar.png" });
  await page.mouse.click(370, 400);
  await page.waitForTimeout(400);
  await page.locator(".threadTitle").first().click({ force: true }).catch(() => undefined);
  await page.screenshot({ path: "test-results/07-phone.png" });
  expect(await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)).toBe(false);

  await page.emulateMedia({ colorScheme: "dark" });
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto("/");
  await page.locator(".threadTitle").first().click();
  await page.screenshot({ path: "test-results/08-dark.png" });

  expect(errors).toEqual([]);
});
