"""Water recorder with persistent per-Gaussian selection."""


def main(argv=None):
    from gaussiansampler.gui.tracked_water_recorder import TrackedWaterRecorderExtension
    from gaussiansampler.scripts.record import main as record_main

    def create_renderer(splat_path):
        from gaussiansampler.sampling.tracked_water_renderer import TrackedWaterRenderer

        return TrackedWaterRenderer(splat_path)

    return record_main(
        argv,
        renderer_factory=create_renderer,
        remote_kind="box",
        recorder_extension=TrackedWaterRecorderExtension(),
    )


if __name__ == "__main__":
    main()
