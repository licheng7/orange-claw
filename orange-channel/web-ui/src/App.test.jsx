import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("./webSocketClient.js", () => ({
  OrangeWebSocketClient: vi.fn().mockImplementation(() => ({
    close: vi.fn(),
    connect: vi.fn(),
    send: vi.fn()
  }))
}));

import { App, PlanChecklist, WaitingQueue, formatQueuePreviewText } from "./App.jsx";

afterEach(() => {
  cleanup();
});

describe("App help dialog", () => {
  it("opens command help in a dialog without appending it to the transcript", () => {
    const { container } = render(<App />);

    fireEvent.click(screen.getByRole("button", { name: "Help" }));

    expect(screen.getByRole("dialog", { name: "可用命令" })).toBeInTheDocument();
    expect(screen.getByText("/new-session")).toBeInTheDocument();
    expect(container.querySelector(".messages")).toBeEmptyDOMElement();
  });

  it("closes command help from the dialog close button", () => {
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: "Help" }));
    fireEvent.click(screen.getByRole("button", { name: "Close help" }));

    expect(screen.queryByRole("dialog", { name: "可用命令" })).not.toBeInTheDocument();
  });

  it("opens slash command help in the same dialog without appending it to the transcript", () => {
    const { container } = render(<App />);

    fireEvent.change(screen.getByPlaceholderText("输入消息"), { target: { value: "/help" } });
    fireEvent.submit(container.querySelector("form"));

    expect(screen.getByRole("dialog", { name: "可用命令" })).toBeInTheDocument();
    expect(container.querySelector(".messages")).toBeEmptyDOMElement();
  });
});

describe("WaitingQueue", () => {
  it("shows the first queued input and an expand affordance in collapsed state", () => {
    const { container } = render(
      <WaitingQueue
        items={[
          { traceId: "trace-1", text: "第一条排队输入\n包含换行", queuePosition: 1 },
          { traceId: "trace-2", text: "第二条排队输入", queuePosition: 2 }
        ]}
      />
    );

    expect(screen.getByText("等待队列")).toBeInTheDocument();
    expect(screen.getByText("2/10")).toBeInTheDocument();
    expect(screen.getByText("点击展开")).toBeInTheDocument();
    expect(screen.getByText("点击收起")).toBeInTheDocument();
    expect(screen.getByText("首条：第一条排队输入 包含换行")).toBeInTheDocument();

    const details = container.querySelector("details");
    const summary = container.querySelector("summary");
    expect(details.open).toBe(false);
    fireEvent.click(summary);
    expect(details.open).toBe(true);
  });

  it("formats long queued input into a stable one-line preview", () => {
    expect(formatQueuePreviewText("  hello\nworld\tagain  ", 30)).toBe("hello world again");
    expect(formatQueuePreviewText("abcdefghijklmnop", 10)).toBe("abcdefg...");
    expect(formatQueuePreviewText("", 10)).toBe("空输入");
  });
});

describe("PlanChecklist", () => {
  it("renders streamed DeepAgents todo snapshots as visible plan items", () => {
    render(
      <PlanChecklist
        total={3}
        items={[
          { content: "Inspect files", status: "in_progress" },
          { content: "Patch tests", status: "pending" }
        ]}
      />
    );

    expect(screen.getByText("doing")).toBeInTheDocument();
    expect(screen.getByText("todo")).toBeInTheDocument();
    expect(screen.getByText("Inspect files")).toBeInTheDocument();
    expect(screen.getByText("Patch tests")).toBeInTheDocument();
    expect(screen.getByText("另 1 项")).toBeInTheDocument();
  });
});
