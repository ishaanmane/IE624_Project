# Inception raises $50 million to build diffusion models for code and text

https://techcrunch.com/2025/11/06/inception-raises-50-million-to-build-diffusion-models-for-code-and-text/

Edit news-inception-50m.json, then set "reviewed": true.

## KP0: Inception, led by Stanford professor Stefano Ermon, has raised $50 million in seed funding to develop diffusion-based AI models for broader applications.
- **P1** (Introduction): With so much money flooding into AI startups, it’s a good time to be an AI researcher with an idea to test out. And if the idea is novel enough, it might be easier to get the resources you need as an independent company instead of inside one of the big labs.
- **P2** (Introduction): That’s the story of Inception, a startup developing diffusion-based AI models that just raised $50 million in seed funding. The round was led by Menlo Ventures, with participation from Mayfield, Innovation Endeavors, Microsoft’s M12 fund, Snowflake Ventures, Databricks Investment, and Nvidia’s venture arm NVentures. Andrew Ng and Andrej Karpathy provided additional angel funding.
- **P3** (Introduction): The leader of the project is Stanford professor Stefano Ermon, whose research focuses on diffusion models — which generate outputs through iterative refinement rather than word-by-word. These models power image-based AI systems like Stable Diffusion, Midjourney, and Sora. Having worked on those systems since before the AI boom made them exciting, Ermon is using Inception to apply the same models to a broader range of tasks.

## KP1: Diffusion models generate outputs through iterative refinement, offering faster and more efficient performance compared to traditional auto-regression models like GPT-5 and Gemini.
- **P4** (Introduction): Together with the funding, the company released a new version of its Mercury model, designed for software development. Mercury has already been integrated into a number of development tools, including ProxyAI, Buildglare, and Kilo Code. Most importantly, Ermon says the diffusion approach will help Inception’s models conserve on two of the most important metrics: latency (response time) and compute cost.
- **P6** (Introduction): Understanding the technical difference requires a bit of background. Diffusion models are structurally different from auto-regression models, which dominate text-based AI services. Auto-regression models like GPT-5 and Gemini work sequentially, predicting each next word or word fragment based on the previously processed material. Diffusion models, trained for image generation, take a more holistic approach, modifying the overall structure of a response incrementally until it matches the desired result.
- **P7** (Introduction): The conventional wisdom is to use auto-regression models for text applications, and that approach has been hugely successful for recent generations of AI models. But a growing body of research suggests diffusion models may perform better when a model is processing large quantities of text or managing data constraints. As Ermon tells it, those qualities become a real advantage when performing operations over large codebases.

## KP2: Inception's Mercury model achieves over 1,000 tokens per second, significantly outperforming existing autoregressive technologies in speed.
- **P9** (Introduction): “We’ve been benchmarked at over 1,000 tokens per second, which is way higher than anything that’s possible using the existing autoregressive technologies,” Ermon says, “because our thing is built to be parallel. It’s built to be really, really fast.”

## KP3: Diffusion models allow for parallel processing, reducing latency and enabling efficient handling of large codebases and data constraints.
- **P8** (Introduction): Diffusion models also have more flexibility in how they utilize hardware, a particularly important advantage as the infrastructure demands of AI become clear. Where auto-regression models have to execute operations one after another, diffusion models can process many operations simultaneously, allowing for significantly lower latency in complex tasks.

## KP4: While diffusion models show promise in efficiency and speed, they are still being evaluated for their performance in text-based applications compared to established auto-regression models.
- **P7** (Introduction): The conventional wisdom is to use auto-regression models for text applications, and that approach has been hugely successful for recent generations of AI models. But a growing body of research suggests diffusion models may perform better when a model is processing large quantities of text or managing data constraints. As Ermon tells it, those qualities become a real advantage when performing operations over large codebases.
